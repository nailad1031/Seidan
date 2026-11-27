// GLMNEXT-26 W27-IMGPREFIX2 (opt-in --image-prefix-reuse 1): identity of the image rows a prompt injects.
// Host only, no engine / CUDA headers.  An "image span" is one run of consecutive image positions (one image: the
// GLM frontend writes <|begin_of_image|> <|image|>*n <|end_of_image|>, so two images are never adjacent).  Its
// digest is SHA-256 over a domain tag, the span's absolute begin and length, the row width and the exact F32 bytes
// of the rows the engine copies into the residual at those positions (embed_rows).  Equal digests therefore mean
// "the engine was / will be given bit-identical inputs at these positions", whatever the image bytes, the
// preprocessing or the encoder were: the check is on what reaches the model, not on what the client sent.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glm::serve {

class Sha256 {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t fill = 0;
    uint64_t total = 0;
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | uint32_t(p[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
public:
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total += n;
        while (n) {
            if (fill == 0 && n >= 64) { block(p); p += 64; n -= 64; continue; }
            const size_t take = std::min<size_t>(64 - fill, n);
            std::memcpy(buf + fill, p, take); fill += take; p += take; n -= take;
            if (fill == 64) { block(buf); fill = 0; }
        }
    }
    std::array<uint8_t, 32> finish() {
        const uint64_t bits = total * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (fill != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = uint8_t(bits >> (56 - 8 * i));
        update(len, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[size_t(4 * i + j)] = uint8_t(h[i] >> (24 - 8 * j));
        return out;
    }
};

inline std::string hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) { s.push_back(d[p[i] >> 4]); s.push_back(d[p[i] & 15]); }
    return s;
}

struct ImageSpan {
    int64_t begin = 0, count = 0;        // absolute prompt positions [begin, begin + count)
    std::array<uint8_t, 32> digest{};    // SHA-256 (see the file comment)
    bool operator==(const ImageSpan& o) const { return begin == o.begin && count == o.count && digest == o.digest; }
    bool operator!=(const ImageSpan& o) const { return !(*this == o); }
};

/// Spans of `positions` (sorted, unique) with their rows (`width` F32 each, row i for positions[i]).
inline std::vector<ImageSpan> image_spans(const std::vector<int32_t>& positions, const float* rows, size_t width) {
    std::vector<ImageSpan> out;
    if (!width) throw std::invalid_argument("image row width");
    for (size_t i = 0; i < positions.size();) {
        if (positions[i] < 0 || (i && positions[i] <= positions[i - 1])) throw std::invalid_argument("image positions");
        size_t j = i + 1;
        while (j < positions.size() && positions[j] == positions[j - 1] + 1) ++j;
        ImageSpan s;
        s.begin = positions[i]; s.count = int64_t(j - i);
        Sha256 h;
        static const char tag[] = "GLMNEXT image span rows v1";
        h.update(tag, sizeof tag);
        const uint64_t meta[3] = {uint64_t(s.begin), uint64_t(s.count), uint64_t(width)};
        for (uint64_t v : meta) { uint8_t le[8]; for (int b = 0; b < 8; ++b) le[b] = uint8_t(v >> (8 * b)); h.update(le, 8); }
        h.update(rows + i * width, (j - i) * width * sizeof(float));   // exact bytes (x86 little endian F32)
        s.digest = h.finish();
        out.push_back(s);
        i = j;
    }
    return out;
}

/// W93-IMGCAPIMPL (W92 S3, case 1b): image_spans with the spans hashed on up to `threads` threads (capped at 16).  The
/// result is the same as image_spans (same spans, same order, same digests): the spans are found and checked serially
/// first, then each span is hashed by exactly the code of image_spans (tag, begin, count, width, rows) into its own
/// slot.  An exception of any worker is rethrown here after all workers are joined.
inline std::vector<ImageSpan> image_spans_parallel(const std::vector<int32_t>& positions, const float* rows, size_t width,
                                                   unsigned threads) {
    std::vector<ImageSpan> out;
    std::vector<size_t> first;                                      // index into positions of each span's first row
    if (!width) throw std::invalid_argument("image row width");
    for (size_t i = 0; i < positions.size();) {
        if (positions[i] < 0 || (i && positions[i] <= positions[i - 1])) throw std::invalid_argument("image positions");
        size_t j = i + 1;
        while (j < positions.size() && positions[j] == positions[j - 1] + 1) ++j;
        ImageSpan s;
        s.begin = positions[i]; s.count = int64_t(j - i);
        out.push_back(s); first.push_back(i);
        i = j;
    }
    auto one = [&](size_t k) {
        ImageSpan& s = out[k];
        Sha256 h;
        static const char tag[] = "GLMNEXT image span rows v1";
        h.update(tag, sizeof tag);
        const uint64_t meta[3] = {uint64_t(s.begin), uint64_t(s.count), uint64_t(width)};
        for (uint64_t v : meta) { uint8_t le[8]; for (int b = 0; b < 8; ++b) le[b] = uint8_t(v >> (8 * b)); h.update(le, 8); }
        h.update(rows + first[k] * width, size_t(s.count) * width * sizeof(float));
        s.digest = h.finish();
    };
    const size_t n = (std::min)((std::min)(size_t(threads ? threads : 1u), size_t(16)), out.size());   // (): windows.h
    if (n <= 1) { for (size_t k = 0; k < out.size(); ++k) one(k); return out; }
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex error_lock;
    auto work = [&] {
        for (size_t k; (k = next.fetch_add(1)) < out.size();) {
            try { one(k); }
            catch (...) { std::lock_guard<std::mutex> g(error_lock); if (!error) error = std::current_exception(); }
        }
    };
    std::vector<std::thread> pool;
    try { for (size_t t = 0; t < n; ++t) pool.emplace_back(work); }
    catch (...) { for (auto& th : pool) th.join(); throw; }          // could not start a thread: the started ones finish
    for (auto& th : pool) th.join();
    if (error) std::rethrow_exception(error);
    return out;
}

/// The image rows a prompt suffix [begin, ...) needs: the positions >= begin (ABSOLUTE, unchanged) and their rows, in
/// order.  Emb is any type with `positions` (int32) and `rows` (float, `width` per position) - ImageEmbeddings in the
/// serve, a test fixture in the host test (W28 F2: the serve's slicing is tested through this one function).
template <class Emb> Emb image_suffix(const Emb& all, size_t begin, size_t width) {
    if (all.rows.size() != all.positions.size() * width) throw std::invalid_argument("image rows / positions");
    Emb out;
    for (size_t i = 0; i < all.positions.size(); ++i) {
        if (all.positions[i] < 0) throw std::invalid_argument("image positions");
        if (size_t(all.positions[i]) < begin) continue;
        out.positions.push_back(all.positions[i]);
        out.rows.insert(out.rows.end(), all.rows.begin() + std::ptrdiff_t(i * width), all.rows.begin() + std::ptrdiff_t((i + 1) * width));
    }
    return out;
}

/// A short identifier of an image set for logs and /metrics: the first 12 hex digits of SHA-256 over the span
/// digests.  It names the images; it carries none of their content.
inline std::string image_set_id(const std::vector<ImageSpan>& spans) {
    if (spans.empty()) return "none";
    Sha256 h;
    for (const auto& s : spans) h.update(s.digest.data(), s.digest.size());
    const auto d = h.finish();
    return hex(d.data(), 6);
}

/// The reuse rule (W27): a cached state of length `length` whose prompt carried `cached` spans may serve a request
/// carrying `current` spans only if every current span that starts before `length` also ends inside it and the
/// current spans before `length` are exactly the cached spans (same count, begins, lengths and digests).  Spans that
/// start at or after `length` are new images in the suffix and are prefilled normally.
inline bool image_prefix_matches(const std::vector<ImageSpan>& cached, const std::vector<ImageSpan>& current, size_t length) {
    size_t k = 0;
    for (const auto& s : current) {
        if (uint64_t(s.begin) >= length) break;
        if (uint64_t(s.begin + s.count) > length) return false;   // an image cut by the boundary: never reuse
        if (k >= cached.size() || cached[k] != s) return false;
        ++k;
    }
    if (k != cached.size()) return false;                         // a cached image is missing from the request
    for (const auto& s : cached) if (uint64_t(s.begin + s.count) > length) return false;
    return true;
}

/// GLMNEXT-32 Phase 1: Scoped image-span prefix matching for [0, length).
/// Rejects negative/empty/poisoned spans in either vector, rejects straddling spans, rejects cached spans extending
/// past `length`, and compares ONLY spans strictly inside [0, length).  A text-only cached state (cached empty)
/// validly matches an image request whose first image starts at pos >= length.
inline bool image_prefix_matches_scoped(const std::vector<ImageSpan>& cached,
                                        const std::vector<ImageSpan>& current,
                                        size_t length) noexcept {
    const uint64_t L = uint64_t(length);
    uint64_t prev_cached_end = 0;
    for (const auto& s : cached) {
        if (s.begin < 0 || s.count <= 0) return false;
        const uint64_t b = uint64_t(s.begin), c = uint64_t(s.count);
        if (b < prev_cached_end) return false;
        if (b >= L || c > L - b) return false;
        prev_cached_end = b + c;
    }
    size_t k = 0;
    uint64_t prev_cur_end = 0;
    for (const auto& s : current) {
        if (s.begin < 0 || s.count <= 0) return false;
        const uint64_t b = uint64_t(s.begin), c = uint64_t(s.count);
        if (b < prev_cur_end || c > uint64_t(INT64_MAX) - b) return false;
        prev_cur_end = b + c;
        if (b >= L) continue;                                     // strictly in suffix [L, ...)
        if (c > L - b) return false;                              // straddles boundary L
        if (k >= cached.size() || cached[k] != s) return false;
        ++k;
    }
    return k == cached.size();
}

}  // namespace strata::glm::serve
