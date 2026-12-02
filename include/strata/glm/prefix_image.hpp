// include/strata/glm/prefix_image.hpp - PrefixImage v1: a completed text-prompt boundary state in this engine's layout.
//
// GLMNEXT-1 W7-P0PREP (P0 of W6-UNIFY): the file a layer-major prefill (glmnext) hands to this engine's decode, and the
// file Engine::export_prefix writes for the array-by-array comparison.  Host only (no CUDA).  The Python twin is
// glmnext reviews/p0_prefix_20261116/prefix_image.py; both write the same bytes (prefix_image_test.cpp holds the digest
// of the tiny vector that test_p0_prefix.py also produces).  Normative description: that directory's SPEC.md §2.
//
//   [0,8) "GLMPFX01"  [8,16) uint64 LE header bytes H  [16,16+H) ASCII lines:
//     schema glmnext.prefix-image.v1
//     meta <key> <value>
//     array <name> <f32|f16> <d0>x<d1>.. <offset> <bytes> <sha256>
//   payload from P = round_up(16+H, 4096); offsets relative to P, 64-aligned, ascending; zero padding; no trailing bytes.
//
// Arrays (n = meta position, R = min(8, n)):
//   kda/<L>/state f32 [64,128,128]  Layer::kda_state ([h][key i][value j])
//   kda/<L>/hist  f32 [3,3,8192]    Layer::hist[q,k,v] each [tap oldest..newest][8192]
//   mla/<L>/latent f16 [n,512], mla/<L>/pooled f16 [n/4,128], mla/<L>/raw_key|raw_gate f16 [R,128] (positions n-R..n-1)
//   hprev f32 [4096] (NextN only), logits f32 [154880] (optional)
//   L = 45: the NextN block's cache (present iff meta nextn = 1, then meta mpos = n).
//
// Native KV image, IN MEMORY ONLY (the RAM prefix cache of a q8 / q4 engine; the file format
// above is unchanged and prefix_image_write / prefix_image_read refuse u8 before creating / reading anything):
//   meta kv_cache_quant q8|q4, meta latent_row_bytes 544|288 (kvq::row_bytes), meta latent_format kvq-g32-f16scale-v1
//   mla/<L>/latent u8 [n, latent_row_bytes]: the device rows byte for byte (codes, then the 16 F16 scales)
// The format of an image (F16 payload / native q8 / native q4 / fast prefill kv_in_place) is decided once, before any
// branch, by prefix_image_classify (exclusive; a partial or duplicated reserved key is refused).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "strata/glm/kv_quant.hpp"

namespace strata::glm {

inline constexpr const char* kPrefixMagic = "GLMPFX01";
inline constexpr const char* kPrefixSchema = "glmnext.prefix-image.v1";
inline constexpr int kPrefixRawRows = 8;
inline constexpr int kPrefixNextN = 45;

/// Incremental SHA-256 (FIPS 180-4), the same digest as rank_sha256 without copying the input.
class PrefixSha256 {
public:
    PrefixSha256() { reset(); }
    void reset() {
        static constexpr uint32_t H0[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
        std::memcpy(h_, H0, sizeof h_); n_ = 0; used_ = 0;
    }
    void update(const void* data, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        n_ += bytes;
        while (bytes) {
            const size_t take = std::min(bytes, size_t(64) - used_);
            std::memcpy(buf_ + used_, p, take); used_ += take; p += take; bytes -= take;
            if (used_ == 64) { block(buf_); used_ = 0; }
        }
    }
    std::string hex() {
        const uint64_t bits = n_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (used_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = uint8_t(bits >> (56 - 8 * i));
        update(len, 8);
        static const char* d = "0123456789abcdef";
        std::string out;
        for (uint32_t x : h_) for (int i = 7; i >= 0; --i) out += d[(x >> (4 * i)) & 15];
        return out;
    }
private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* b) {
        static constexpr uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(b[4*i]) << 24) | (uint32_t(b[4*i+1]) << 16) | (uint32_t(b[4*i+2]) << 8) | b[4*i+3];
        for (int i = 16; i < 64; ++i)
            w[i] = w[i-16] + (rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3)) + w[i-7] +
                   (rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10));
        uint32_t a=h_[0],bb=h_[1],c=h_[2],dd=h_[3],e=h_[4],f=h_[5],g=h_[6],z=h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t = z + (rotr(e,6) ^ rotr(e,11) ^ rotr(e,25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t u = (rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            z = g; g = f; f = e; e = dd + t; dd = c; c = bb; bb = a; a = t + u;
        }
        h_[0]+=a; h_[1]+=bb; h_[2]+=c; h_[3]+=dd; h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=z;
    }
    uint32_t h_[8];
    uint64_t n_ = 0;
    uint8_t buf_[64];
    size_t used_ = 0;
};

inline std::string prefix_sha256(const void* data, size_t bytes) { PrefixSha256 s; s.update(data, bytes); return s.hex(); }

/// GLMNEXT-26 W239 build 5 Part 3: an allocator whose one-argument construct default-initializes (a byte stays as it is),
/// so PrefixBytes::resize(n) does not write the n bytes (no demand-zero fault on a fresh block, no memset on a reused
/// one).  Every other construct (assign(n, v), push_back, copies) is the std::allocator one.  Whoever resizes must write
/// every byte before it is read: PrefixImage::put / PrefixBufferPool::take with zero_init = true memset them (W238 M4).
template <class T>
struct PrefixDefaultInitAlloc : std::allocator<T> {
    using Base = std::allocator<T>;
    template <class U> struct rebind { using other = PrefixDefaultInitAlloc<U>; };
    PrefixDefaultInitAlloc() noexcept = default;
    template <class U> PrefixDefaultInitAlloc(const PrefixDefaultInitAlloc<U>&) noexcept {}
    template <class U>
    void construct(U* p) noexcept(std::is_nothrow_default_constructible<U>::value) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};
template <class T, class U>
bool operator==(const PrefixDefaultInitAlloc<T>&, const PrefixDefaultInitAlloc<U>&) noexcept { return true; }
template <class T, class U>
bool operator!=(const PrefixDefaultInitAlloc<T>&, const PrefixDefaultInitAlloc<U>&) noexcept { return false; }
using PrefixBytes = std::vector<uint8_t, PrefixDefaultInitAlloc<uint8_t>>;

/// Bytes of one element of `dtype`: f32 4, f16 2, u8 1 (a native KV latent, in memory only), anything else 0
/// (unknown: refused by put, the writer, the reader and the layout checks).
inline size_t prefix_dtype_item(const std::string& dtype) noexcept {
    return dtype == "f32" ? 4 : dtype == "f16" ? 2 : dtype == "u8" ? 1 : 0;
}

struct PrefixArray {
    std::string name, dtype;          // dtype "f32" | "f16" (files and every image) | "u8" (native KV latent, memory only)
    std::vector<int64_t> shape;
    PrefixBytes data;                 // W239 Part 3: PrefixBytes (was std::vector<uint8_t>; the same operations)
    size_t elements() const { size_t n = 1; for (auto d : shape) n *= size_t(d); return n; }
    size_t item() const { return prefix_dtype_item(dtype); }
};

struct PrefixImage {
    std::vector<std::pair<std::string, std::string>> meta;   // file order
    std::vector<PrefixArray> arrays;                          // file order
    const PrefixArray* find(const std::string& name) const {
        for (const auto& a : arrays) if (a.name == name) return &a;
        return nullptr;
    }
    std::string get(const std::string& key, const std::string& def = std::string()) const {
        for (const auto& kv : meta) if (kv.first == key) return kv.second;
        return def;
    }
    /// The key's value, nullptr when the image has no such key (get() cannot tell that from an empty value).
    const std::string* find_meta(const std::string& key) const noexcept {
        for (const auto& kv : meta) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    void set(const std::string& key, const std::string& value) {
        for (auto& kv : meta) if (kv.first == key) { kv.second = value; return; }
        meta.emplace_back(key, value);
    }
    /// A new array of the shape's bytes: zeroed (the 8fd12da5 behaviour), or with zero_init = false not written at all
    /// (W239 Part 3: the caller writes every byte before any read).  W238 M4: resize + memset, not assign(n, 0) (which
    /// would construct byte by byte through the allocator).
    /// an unknown dtype (item() == 0) throws std::invalid_argument (never an empty array of the wrong size).
    PrefixArray& put(const std::string& name, const std::string& dtype, std::vector<int64_t> shape, bool zero_init = true) {
        if (prefix_dtype_item(dtype) == 0) throw std::invalid_argument("prefix image: unknown dtype " + dtype + " of " + name);
        PrefixArray a; a.name = name; a.dtype = dtype; a.shape = std::move(shape);
        const size_t bytes = a.elements() * a.item();
        a.data.resize(bytes);
        if (zero_init && bytes) std::memset(a.data.data(), 0, bytes);
        arrays.push_back(std::move(a));
        return arrays.back();
    }
};

/// GLMNEXT-26 W239 build 5 Part 3 (STRATA_GLM_FAST_PREFILL_OPT, bit 0): the arrays' host buffers kept between fast
/// prefill requests, by array name.  take() and recycle() only move vectors (one image's bytes at a time: no second copy
/// alive); recycle() keeps the capacity with size 0 (nothing readable), then trims to max_bytes (0 = no limit, W238 M5)
/// by dropping the largest buffers first.  Engine thread only.
struct PrefixBufferPool {
    std::map<std::string, PrefixBytes> bufs;
    uint64_t max_bytes = 0;                               // STRATA_GLM_FAST_PREFILL_POOL_MAX_MB << 20; 0 = unlimited
    void clear() noexcept { bufs.clear(); }
    uint64_t capacity_bytes() const noexcept {
        uint64_t t = 0;
        for (const auto& kv : bufs) t += kv.second.capacity();
        return t;
    }
    /// A buffer of `bytes` for array `name`: the kept one when its capacity suffices (no allocation), else a fresh one of
    /// exactly `bytes` (the kept one freed first: no 1.5x growth, no two buffers).  zero_init: memset (W238 M4).
    PrefixBytes take(const std::string& name, size_t bytes, bool zero_init) {
        PrefixBytes v;
        const auto it = bufs.find(name);
        if (it != bufs.end()) {
            v = std::move(it->second);
            bufs.erase(it);
        }
        v.clear();
        if (v.capacity() < bytes) {
            PrefixBytes().swap(v);
            v.reserve(bytes);
        }
        v.resize(bytes);
        if (zero_init && bytes) std::memset(v.data(), 0, bytes);
        return v;
    }
    /// The image's arrays back into the pool (sizes 0), the image emptied.  W238 S7: a failure to keep one (the map's
    /// node allocation) frees that buffer instead.
    void recycle(PrefixImage& img) noexcept {
        for (auto& a : img.arrays) {
            a.data.clear();
            if (a.data.capacity() == 0) continue;
            try {
                auto it = bufs.find(a.name);
                if (it == bufs.end()) bufs.emplace(a.name, std::move(a.data));
                else if (it->second.capacity() < a.data.capacity()) it->second = std::move(a.data);   // keep the larger
            } catch (...) {
                PrefixBytes().swap(a.data);
            }
            PrefixBytes().swap(a.data);
        }
        img.arrays.clear();
        img.meta.clear();
        trim();
    }
    /// Drops the largest buffers until the total capacity is at most max_bytes (no limit when 0).
    void trim() noexcept {
        if (!max_bytes) return;
        while (!bufs.empty() && capacity_bytes() > max_bytes) {
            auto big = bufs.begin();
            for (auto it = bufs.begin(); it != bufs.end(); ++it)
                if (it->second.capacity() > big->second.capacity()) big = it;
            bufs.erase(big);
        }
    }
};

namespace prefix_detail {
inline bool key_ok(const std::string& k, bool name) {
    if (k.empty()) return false;
    for (char c : k)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || (name ? c == '/' : c == '.'))) return false;
    return true;
}
inline bool value_ok(const std::string& v) {
    for (char c : v) if (c < 32 || c > 126) return false;
    return true;
}
inline bool is_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}
inline uint64_t round_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
inline bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || s.size() > 19) return false;
    out = 0;
    for (char c : s) { if (c < '0' || c > '9') return false; out = out * 10 + uint64_t(c - '0'); }
    return true;
}
inline std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out; size_t p = 0;
    for (;;) { const size_t q = s.find(sep, p); out.push_back(s.substr(p, q == std::string::npos ? q : q - p));
               if (q == std::string::npos) break; p = q + 1; }
    return out;
}
struct File {
    std::FILE* f = nullptr;
    ~File() { if (f) std::fclose(f); }
};
inline std::FILE* open_file(const std::string& path, const char* mode) {
#ifdef _MSC_VER
    std::FILE* f = nullptr;
    return fopen_s(&f, path.c_str(), mode) == 0 ? f : nullptr;
#else
    return std::fopen(path.c_str(), mode);
#endif
}
}  // namespace prefix_detail

/// Writes `img` (structure only; prefix_image_check_layout checks the model geometry).  Refuses to overwrite.
inline bool prefix_image_write(const std::string& path, const PrefixImage& img, std::string& err) {
    using namespace prefix_detail;
    std::string header = std::string("schema ") + kPrefixSchema + "\n";
    for (const auto& kv : img.meta) {
        if (!key_ok(kv.first, false) || !value_ok(kv.second)) { err = "prefix image: bad meta " + kv.first; return false; }
        header += "meta " + kv.first + " " + kv.second + "\n";
    }
    std::vector<uint64_t> offs;
    uint64_t at = 0;
    for (const auto& a : img.arrays) {
        // the file's dtypes are f32 / f16 only (an explicit allow list, checked before the file is created): a native KV
        // image (u8 latent) never leaves memory
        if (a.dtype == "u8") { err = "prefix image: bad array " + a.name + " (a u8 native KV latent is memory only)"; return false; }
        if (!key_ok(a.name, true) || (a.dtype != "f32" && a.dtype != "f16") || a.shape.empty() || a.shape.size() > 4 ||
            a.data.size() != a.elements() * a.item()) { err = "prefix image: bad array " + a.name; return false; }
        at = round_up(at, 64); offs.push_back(at);
        std::string dims;
        for (size_t i = 0; i < a.shape.size(); ++i) dims += (i ? "x" : "") + std::to_string(a.shape[i]);
        header += "array " + a.name + " " + a.dtype + " " + dims + " " + std::to_string(at) + " " +
                  std::to_string(a.data.size()) + " " + prefix_sha256(a.data.data(), a.data.size()) + "\n";
        at += a.data.size();
    }
    {   // never overwrite: an existing file is an error
        File probe; probe.f = open_file(path, "rb");
        if (probe.f) { err = "prefix image: refusing to overwrite " + path; return false; }
    }
    File out; out.f = open_file(path, "wb");
    if (!out.f) { err = "prefix image: cannot create " + path; return false; }
    const uint64_t hlen = header.size(), start = round_up(16 + hlen, 4096);
    uint8_t len[8]; for (int i = 0; i < 8; ++i) len[i] = uint8_t(hlen >> (8 * i));
    std::vector<uint8_t> zeros(4096, 0);
    bool ok = std::fwrite(kPrefixMagic, 1, 8, out.f) == 8 && std::fwrite(len, 1, 8, out.f) == 8 &&
              std::fwrite(header.data(), 1, header.size(), out.f) == header.size() &&
              std::fwrite(zeros.data(), 1, size_t(start - 16 - hlen), out.f) == size_t(start - 16 - hlen);
    uint64_t pos = 0;
    for (size_t i = 0; ok && i < img.arrays.size(); ++i) {
        ok = std::fwrite(zeros.data(), 1, size_t(offs[i] - pos), out.f) == size_t(offs[i] - pos) &&
             (img.arrays[i].data.empty() ||
              std::fwrite(img.arrays[i].data.data(), 1, img.arrays[i].data.size(), out.f) == img.arrays[i].data.size());
        pos = offs[i] + img.arrays[i].data.size();
    }
    ok = ok && std::fflush(out.f) == 0;
    if (!ok) { err = "prefix image: write failed " + path; return false; }
    return true;
}

/// Strict reader: magic, schema, header grammar, offsets / alignment / zero padding, byte counts, sha256 of every
/// array, no trailing bytes.  Geometry is prefix_image_check_layout's job.
inline bool prefix_image_read(const std::string& path, PrefixImage& img, std::string& err) {
    using namespace prefix_detail;
    img = PrefixImage{};
    File in; in.f = open_file(path, "rb");
    if (!in.f) { err = "prefix image: cannot open " + path; return false; }
    auto fail = [&](const std::string& why) { err = "prefix image: " + why + " (" + path + ")"; img = PrefixImage{}; return false; };
    char magic[8]; uint8_t len[8];
    if (std::fread(magic, 1, 8, in.f) != 8 || std::memcmp(magic, kPrefixMagic, 8) || std::fread(len, 1, 8, in.f) != 8)
        return fail("magic");
    uint64_t hlen = 0; for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | len[i];
    if (hlen < 1 || hlen > (1u << 20)) return fail("header length");
    std::string header(size_t(hlen), '\0');
    if (std::fread(&header[0], 1, header.size(), in.f) != header.size() || header.back() != '\n') return fail("header");
    for (char c : header) if (c != '\n' && (c < 32 || c > 126)) return fail("header is not printable ASCII");
    auto lines = split(header.substr(0, header.size() - 1), '\n');
    if (lines.empty() || lines[0] != std::string("schema ") + kPrefixSchema) return fail("schema");
    struct Rec { std::string digest; uint64_t off, bytes; };
    std::vector<Rec> recs;
    std::set<std::string> keys, names;
    for (size_t i = 1; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        if (l.compare(0, 5, "meta ") == 0) {
            const size_t sp = l.find(' ', 5);
            if (sp == std::string::npos) return fail("meta line");
            const std::string k = l.substr(5, sp - 5), v = l.substr(sp + 1);
            if (!key_ok(k, false) || !keys.insert(k).second) return fail("meta key/duplicate " + k);
            img.meta.emplace_back(k, v);
        } else if (l.compare(0, 6, "array ") == 0) {
            auto f = split(l.substr(6), ' ');
            if (f.size() != 6) return fail("array fields");
            PrefixArray a; a.name = f[0]; a.dtype = f[1];
            if (!key_ok(a.name, true) || !names.insert(a.name).second || (a.dtype != "f32" && a.dtype != "f16"))
                return fail("array name/dtype/duplicate " + a.name);
            auto dims = split(f[2], 'x');
            if (dims.empty() || dims.size() > 4) return fail("array rank " + a.name);
            for (auto& d : dims) { uint64_t v; if (!parse_u64(d, v) || v > (1u << 30)) return fail("array dim " + a.name);
                                   a.shape.push_back(int64_t(v)); }
            uint64_t off, bytes;
            if (!parse_u64(f[3], off) || !parse_u64(f[4], bytes) || !is_hex64(f[5])) return fail("array record " + a.name);
            if (bytes != uint64_t(a.elements()) * a.item() || bytes > (1ull << 31)) return fail("array bytes " + a.name);
            recs.push_back({f[5], off, bytes});
            img.arrays.push_back(std::move(a));
        } else return fail("unknown header line");
    }
    const uint64_t start = round_up(16 + hlen, 4096);
    std::vector<uint8_t> pad(size_t(start - 16 - hlen));
    if (std::fread(pad.data(), 1, pad.size(), in.f) != pad.size()) return fail("header padding");
    for (auto c : pad) if (c) return fail("header padding not zero");
    uint64_t at = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
        if (recs[i].off % 64 || recs[i].off < at) return fail("array offset " + img.arrays[i].name);
        std::vector<uint8_t> gap(size_t(recs[i].off - at));
        if (std::fread(gap.data(), 1, gap.size(), in.f) != gap.size()) return fail("array padding");
        for (auto c : gap) if (c) return fail("array padding not zero");
        auto& d = img.arrays[i].data;
        d.resize(size_t(recs[i].bytes));
        if (!d.empty() && std::fread(d.data(), 1, d.size(), in.f) != d.size()) return fail("short payload " + img.arrays[i].name);
        if (prefix_sha256(d.data(), d.size()) != recs[i].digest) return fail("sha256 mismatch " + img.arrays[i].name);
        at = recs[i].off + recs[i].bytes;
    }
    uint8_t extra;
    if (std::fread(&extra, 1, 1, in.f) != 0) return fail("trailing bytes");
    return true;
}

/// The model geometry an engine expects: KDA layer ids, trunk MLA layer ids, whether the NextN block is loaded.
struct PrefixLayout {
    std::vector<int> kda, mla;
    bool nextn = false;
    int kda_heads = 64, kda_dim = 128, kda_inner = 8192, latent = 512, idx = 128, embd = 4096, vocab = 154880;
    // the engine's latent cache mode (kvq: 0 fp16, 1 q8, 2 q4) and stored row bytes.  A native image is
    // accepted only with the same mode and row bytes; an F16 image is accepted in every mode (q8 / q4 re-quantize it).
    int kv_quant = 0;
    int64_t latent_row_bytes = 1024;
};

// ---- the image's format, decided once and exclusively ---------------------------------
inline constexpr const char* kPrefixMetaKvQuant = "kv_cache_quant";
inline constexpr const char* kPrefixMetaLatentRowBytes = "latent_row_bytes";
inline constexpr const char* kPrefixMetaLatentFormat = "latent_format";
inline constexpr const char* kPrefixMetaKvInPlace = "kv_in_place";

enum class PrefixImageFormat : uint8_t {
    F16 = 0,          // the v1 payload (mla/<L>/latent f16 [n,512]); no reserved KV key
    NativeQ8 = 1,     // mla/<L>/latent u8 [n,544] + the three native keys (memory only)
    NativeQ4 = 2,     // mla/<L>/latent u8 [n,288] + the three native keys (memory only)
    KvInPlace = 3,    // meta kv_in_place 1: latent / pooled already written by the fast prefill DLL (no latent array)
};
inline const char* prefix_image_format_name(PrefixImageFormat f) noexcept {
    switch (f) {
        case PrefixImageFormat::F16: return "f16";
        case PrefixImageFormat::NativeQ8: return "native_q8";
        case PrefixImageFormat::NativeQ4: return "native_q4";
        case PrefixImageFormat::KvInPlace: return "kv_in_place";
    }
    return "?";
}
struct PrefixImageFormatInfo {
    PrefixImageFormat format = PrefixImageFormat::F16;
    int kv_quant = 0;                     // kvq mode of a native latent (0 for F16 / kv_in_place)
    int64_t latent_row_bytes = 1024;      // stored bytes of one native latent row (1024 for F16 / kv_in_place)
    bool native() const noexcept { return format == PrefixImageFormat::NativeQ8 || format == PrefixImageFormat::NativeQ4; }
};

/// The image's format from its meta only (no array is read; no side effect): exclusive, decided once before any
/// branch on it (import_prefix, check_layout, check_kv_in_place_layout, PrefixCache::put / commit).  Refused (false +
/// err): a reserved key (kv_cache_quant, latent_row_bytes, latent_format, kv_in_place) present more than once; a
/// kv_in_place that is not "1"; one or two of the three native keys without the others; kv_cache_quant other than
/// q8 / q4 (fp16 is never tagged); latent_row_bytes not exactly kvq::row_bytes(mode) in decimal; an unknown
/// latent_format; the native keys together with kv_in_place.
inline bool prefix_image_classify(const PrefixImage& img, PrefixImageFormatInfo& out, std::string& err) {
    out = PrefixImageFormatInfo{};
    const char* keys[4] = {kPrefixMetaKvQuant, kPrefixMetaLatentRowBytes, kPrefixMetaLatentFormat, kPrefixMetaKvInPlace};
    int count[4] = {0, 0, 0, 0};
    const std::string* val[4] = {nullptr, nullptr, nullptr, nullptr};
    for (const auto& kv : img.meta)
        for (int k = 0; k < 4; ++k)
            if (kv.first == keys[k]) { ++count[k]; val[k] = &kv.second; }
    for (int k = 0; k < 4; ++k)
        if (count[k] > 1) { err = std::string("prefix image: duplicate meta ") + keys[k]; return false; }
    const bool in_place = count[3] == 1;
    if (in_place && *val[3] != "1") { err = "prefix image: meta kv_in_place must be 1 when present"; return false; }
    const int native_keys = count[0] + count[1] + count[2];
    if (native_keys != 0 && native_keys != 3) {
        err = "prefix image: partial native KV meta (kv_cache_quant, latent_row_bytes and latent_format go together)";
        return false;
    }
    if (native_keys == 3 && in_place) { err = "prefix image: a native KV image cannot be kv_in_place"; return false; }
    if (in_place) { out.format = PrefixImageFormat::KvInPlace; return true; }
    if (native_keys == 0) return true;   // F16
    // the whole std::string, its length included (never c_str()): "q8" followed by a NUL byte and more is refused
    const std::string& tag = *val[0];
    const int mode = tag == kvq::name(kvq::kQ8) ? kvq::kQ8 : tag == kvq::name(kvq::kQ4) ? kvq::kQ4 : -1;
    if (mode < 0) {
        err = "prefix image: meta kv_cache_quant " + *val[0] + " is not a native mode (q8 | q4)";
        return false;
    }
    if (*val[1] != std::to_string(kvq::row_bytes(mode))) {
        err = "prefix image: meta latent_row_bytes " + *val[1] + " is not " + std::to_string(kvq::row_bytes(mode)) + " (" +
              kvq::name(mode) + ")";
        return false;
    }
    if (*val[2] != kvq::latent_format(mode)) { err = "prefix image: unknown latent_format " + *val[2]; return false; }
    out.format = mode == kvq::kQ8 ? PrefixImageFormat::NativeQ8 : PrefixImageFormat::NativeQ4;
    out.kv_quant = mode;
    out.latent_row_bytes = kvq::row_bytes(mode);
    return true;
}

namespace prefix_detail {
/// "mla/<digits>/latent"
inline bool is_latent_name(const std::string& n) {
    if (n.size() < 12 || n.compare(0, 4, "mla/") != 0 || n.compare(n.size() - 7, 7, "/latent") != 0) return false;
    for (size_t i = 4; i < n.size() - 7; ++i) if (n[i] < '0' || n[i] > '9') return false;
    return true;
}
/// every row of a native latent array is well formed (kvq::row_valid).  Checked always (also with
/// check_finite = false): the F16 element scan never reads a u8 array.
/// The byte count of `a`'s shape (elements x item), or false: an unknown dtype, a negative dimension, or a product
/// that does not fit size_t (checked before each multiplication, so [2^59, 544] cannot wrap around to 0).
inline bool array_shape_bytes(const PrefixArray& a, size_t& bytes) {
    size_t n = a.item();
    if (n == 0) return false;
    for (const int64_t d : a.shape) {
        if (d < 0) return false;
        const uint64_t u = uint64_t(d);
        if (u > uint64_t(SIZE_MAX)) return false;
        if (u != 0 && n > SIZE_MAX / size_t(u)) return false;
        n *= size_t(u);
    }
    bytes = n;
    return true;
}
inline bool native_rows_ok(const PrefixArray& a, int mode, int64_t row_bytes) {
    const size_t rows = a.shape.empty() ? 0 : size_t(a.shape[0]);
    for (size_t r = 0; r < rows; ++r)
        if (!kvq::row_valid(a.data.data() + r * size_t(row_bytes), mode)) return false;
    return true;
}
}  // namespace prefix_detail

/// The storage shape of an image of a known format, without the model geometry (PrefixCache::put / commit; the layout
/// checks are stricter): array names unique, every dtype known with the shape's byte count; F16 / kv_in_place: no u8
/// array; native: every mla/<L>/latent is u8 [rows, latent_row_bytes] (at least one), no other u8 array.
inline bool prefix_image_storage_ok(const PrefixImage& img, const PrefixImageFormatInfo& fmt, std::string& err) {
    std::set<std::string> seen;
    size_t latents = 0;
    for (const auto& a : img.arrays) {
        if (!seen.insert(a.name).second) { err = "prefix image: duplicate array " + a.name; return false; }
        if (a.item() == 0) { err = "prefix image: unknown dtype " + a.dtype + " of " + a.name; return false; }
        size_t bytes = 0;
        if (!prefix_detail::array_shape_bytes(a, bytes)) { err = "prefix image: bad shape of " + a.name; return false; }
        if (a.data.size() != bytes) { err = "prefix image: bytes of " + a.name; return false; }
        const bool latent = prefix_detail::is_latent_name(a.name);
        if (fmt.native() && latent) {
            // at least one row (a 0-row pooled array of a short image stays valid; a native latent never has 0 rows)
            if (a.dtype != "u8" || a.shape.size() != 2 || a.shape[0] <= 0 || a.shape[1] != fmt.latent_row_bytes) {
                err = "prefix image: native latent dtype/shape of " + a.name;
                return false;
            }
            ++latents;
        } else if (a.dtype == "u8") {
            err = "prefix image: u8 array " + a.name + " in a " + prefix_image_format_name(fmt.format) + " image";
            return false;
        }
    }
    if (fmt.native() && latents == 0) { err = "prefix image: native KV image without a latent array"; return false; }
    return true;
}

/// Checks an image against `lay`: meta (position, mpos, nextn, raw_rows, raw_begin, layout), the exact array set,
/// dtypes, shapes and finiteness.  An image with NextN arrays may be imported into an engine without NextN (they are
/// then ignored: *ignored_nextn = true); the reverse is an error.  Returns n.
/// GLMNEXT-26 W239 build 5 Part 3: every array's byte count must be its shape's (W238 S8: checked always, also by
/// default; before, a short array was read past its end); check_finite = false skips only the per-element finiteness
/// scan (the engine passes false only for an in-memory image whose sink verified every element, FastSinkC2).
/// the format comes from prefix_image_classify first (a kv_in_place image is refused here: it has its own
/// check, fastpf::check_kv_in_place_layout).  A native image needs lay.kv_quant / lay.latent_row_bytes to match and
/// every mla/<L>/latent as u8 [n, row]; its rows are checked by kvq::row_valid even with check_finite = false.  Array
/// names must be unique (a duplicate can no longer stand in for a missing array).
inline int64_t prefix_image_check_layout(const PrefixImage& img, const PrefixLayout& lay, int64_t capacity,
                                         bool* ignored_nextn, std::string& err, bool check_finite = true) {
    using namespace prefix_detail;
    if (ignored_nextn) *ignored_nextn = false;
    PrefixImageFormatInfo fmt;
    if (!prefix_image_classify(img, fmt, err)) return -1;
    if (fmt.format == PrefixImageFormat::KvInPlace) {
        err = "prefix image: a kv_in_place image is checked by check_kv_in_place_layout only";
        return -1;
    }
    const bool native = fmt.native();
    if (native && (lay.kv_quant != fmt.kv_quant || lay.latent_row_bytes != fmt.latent_row_bytes)) {
        err = std::string("prefix import: kv_cache_quant ") + kvq::name(fmt.kv_quant) + " (native) does not match the engine's " +
              kvq::name(lay.kv_quant);
        return -1;
    }
    uint64_t n = 0, mpos = 0, rr = 0, rb = 0;
    const std::string nx = img.get("nextn");
    if (!parse_u64(img.get("position"), n) || n < 1 || !parse_u64(img.get("mpos"), mpos) ||
        !parse_u64(img.get("raw_rows"), rr) || !parse_u64(img.get("raw_begin"), rb) || (nx != "0" && nx != "1") ||
        img.get("layout") != "prod-v1" || !is_hex64(img.get("tokens_sha256"))) { err = "prefix image: meta"; return -1; }
    const bool has_nextn = nx == "1";
    const uint64_t R = std::min<uint64_t>(kPrefixRawRows, n);
    if (mpos != (has_nextn ? n : 0) || rr != R || rb != n - R) { err = "prefix image: mpos / raw tail meta"; return -1; }
    if (int64_t(n) > capacity) { err = "prefix image: position exceeds the engine context"; return -1; }
    if (lay.nextn && !has_nextn) { err = "prefix image: the engine has NextN loaded but the image has no NextN state"; return -1; }
    if (!lay.nextn && has_nextn && ignored_nextn) *ignored_nextn = true;
    std::map<std::string, std::pair<std::string, std::vector<int64_t>>> want;
    for (int L : lay.kda) {
        want["kda/" + std::to_string(L) + "/state"] = {"f32", {lay.kda_heads, lay.kda_dim, lay.kda_dim}};
        want["kda/" + std::to_string(L) + "/hist"] = {"f32", {3, 3, lay.kda_inner}};
    }
    std::vector<int> mla = lay.mla;
    if (has_nextn) mla.push_back(kPrefixNextN);
    for (int L : mla) {
        const std::string p = "mla/" + std::to_string(L) + "/";
        if (native) want[p + "latent"] = {"u8", {int64_t(n), int64_t(fmt.latent_row_bytes)}};
        else want[p + "latent"] = {"f16", {int64_t(n), lay.latent}};
        want[p + "pooled"] = {"f16", {int64_t(n / 4), lay.idx}};
        want[p + "raw_key"] = {"f16", {int64_t(R), lay.idx}};
        want[p + "raw_gate"] = {"f16", {int64_t(R), lay.idx}};
    }
    if (has_nextn) want["hprev"] = {"f32", {lay.embd}};
    if (img.find("logits")) want["logits"] = {"f32", {lay.vocab}};
    if (want.size() != img.arrays.size()) { err = "prefix image: array set size differs from the engine's layout"; return -1; }
    std::set<std::string> seen;
    for (const auto& a : img.arrays) {
        if (!seen.insert(a.name).second) { err = "prefix image: duplicate array " + a.name; return -1; }
        auto it = want.find(a.name);
        if (it == want.end()) { err = "prefix image: unexpected array " + a.name; return -1; }
        if (a.dtype != it->second.first || a.shape != it->second.second) { err = "prefix image: dtype/shape of " + a.name; return -1; }
        const size_t count = a.elements();
        if (a.data.size() != count * a.item()) { err = "prefix image: bytes of " + a.name; return -1; }
        if (a.dtype == "u8") {                        // a native latent (the only u8 in `want`): rows, never the F16 scan
            if (!native_rows_ok(a, fmt.kv_quant, fmt.latent_row_bytes)) { err = "prefix image: invalid native row in " + a.name; return -1; }
            continue;
        }
        if (!check_finite) continue;
        for (size_t i = 0; i < count; ++i) {
            bool finite;
            if (a.dtype == "f32") { float v; std::memcpy(&v, a.data.data() + 4 * i, 4); finite = std::isfinite(v); }
            else { uint16_t h; std::memcpy(&h, a.data.data() + 2 * i, 2); finite = (h & 0x7C00) != 0x7C00; }
            if (!finite) { err = "prefix image: nonfinite value in " + a.name; return -1; }
        }
    }
    return int64_t(n);
}

/// sha256 of int32 LE token ids, as meta tokens_sha256.
inline std::string prefix_tokens_sha256(const int32_t* ids, size_t n) {
    std::vector<uint8_t> b(n * 4);
    for (size_t i = 0; i < n; ++i) for (int k = 0; k < 4; ++k) b[4 * i + k] = uint8_t(uint32_t(ids[i]) >> (8 * k));
    return prefix_sha256(b.data(), b.size());
}

}  // namespace strata::glm
