// src/glm/fast_prefill_convert_test.cpp - host test of include/strata/glm/fast_prefill_convert.hpp (GLMNEXT-26 C2, W145).
// No GPU, no CUDA, no model open.  Reads tests/fast_prefill/vectors and, with --golden, the w143 lmte64 handoffs and
// images (read only, streamed: never copied).  Writes only into --tmp (a header text when a vector differs).
//
//   cl /nologo /std:c++17 /EHsc /O2 /utf-8 /W4 /I include src/glm/fast_prefill_convert_test.cpp
//   fast_prefill_convert_test [--vectors tests/fast_prefill/vectors] [--golden DIR] [--cases a,b,c] [--skip-p0img-payload] [--tmp DIR]
//     --golden  docs/notes/lmte64: p/<case>/e1/{handoff/prefix.json,handoff/state.bin,
//               logits.f32,tokens.json,image.p0img,e1_result.json}.  Peak RAM about the largest image (x01: ~1.0 GB).
//
// 1. the writer layout: the p0 tiny image hashed the way prefix_image_write lays it out == tiny_vector.sha256.
// 2. synthetic vectors (make_vectors.py): a deterministic payload in the DLL's emit order and 4 MiB chunks -> EmitCollector
//    -> the whole image file's sha256 == the copied convert_glmnext.convert() + prefix_image.write() (n = 3, 4, 37, 40, 41;
//    ring 8 and 8256; kv_in_place; extra meta) and the header text == Python's; spot checks of the hist transpose, raw tail,
//    hprev; the same image from another key order and from small chunks.
// 3. refusals (native_adapter.Collector): unknown kind / L, type, duplicate, gap, bounds, empty / > 4 MiB chunk, null,
//    nonfinite F32 / F16 / BF16, missing target, NextN missing, pos mismatch (ids count, rows), kv_in_place kinds 5 / 8,
//    another ring, after finish, bad constructor arguments.
// 4. --golden: each e1/handoff (prefix.json + state.bin, per-array sha256 checked while streamed) is replayed as the DLL's
//    emit stream with e1/logits.f32 and e1/tokens.json; the image's arrays (set, dtype, shape, bytes, sha256) == the
//    image.p0img header's array lines and the core meta == its meta (the whole file is not compared: the p0img meta has
//    extra provenance keys).  The p0img payload is streamed against its own header unless --skip-p0img-payload.
// 6. W245 build 6a C1: all_finite_swar == all_finite_scalar (all 65,536 F16 / BF16 patterns, F32 edges, lengths 0..67
//    x offsets 0..7, random words) and EmitCollector with fast_finite_swar true == false (images, refusals).
#include "strata/glm/fast_prefill_convert.hpp"
#include "strata/glm/fast_prefill_plan.hpp"   // fastpf::json (prefix.json, tokens.json, e1_result.json), detail::split

#include <chrono>
#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <vector>

using namespace strata::glm;
using namespace strata::glm::fastpf;

namespace {
int failures = 0, skips = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
void skip(const std::string& what) {
    std::printf("skip %s\n", what.c_str());
    ++skips;
}
bool slurp(const std::string& path, std::string& out) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) return false;
    std::ostringstream s;
    s << f.rdbuf();
    out = s.str();
    return !f.bad();
}
bool spit(const std::string& path, const std::string& data) {
    std::ofstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::trunc);
    f.write(data.data(), std::streamsize(data.size()));
    return bool(f);
}
template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

// ------------------------------------------------------------------------------------------------- writer layout
struct FileDigest {
    std::string sha, header;
    uint64_t bytes = 0;
};
/// prefix_image_write's header text (array sha256 included).
std::string image_header(const PrefixImage& img, std::vector<uint64_t>* offsets = nullptr) {
    std::string header = std::string("schema ") + kPrefixSchema + "\n";
    for (const auto& kv : img.meta) header += "meta " + kv.first + " " + kv.second + "\n";
    uint64_t at = 0;
    for (const auto& a : img.arrays) {
        at = (at + 63) / 64 * 64;
        if (offsets) offsets->push_back(at);
        std::string dims;
        for (size_t i = 0; i < a.shape.size(); ++i) dims += (i ? "x" : "") + std::to_string(a.shape[i]);
        header += "array " + a.name + " " + a.dtype + " " + dims + " " + std::to_string(at) + " " + std::to_string(a.data.size()) + " " +
                  prefix_sha256(a.data.data(), a.data.size()) + "\n";
        at += a.data.size();
    }
    return header;
}
/// The sha256 of the file prefix_image_write would write for `img` (and prefix_image.write in Python), without writing it.
FileDigest image_file_digest(const PrefixImage& img) {
    FileDigest d;
    std::vector<uint64_t> offs;
    d.header = image_header(img, &offs);
    PrefixSha256 s;
    s.update(kPrefixMagic, 8);
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = uint8_t(uint64_t(d.header.size()) >> (8 * i));
    s.update(len, 8);
    s.update(d.header.data(), d.header.size());
    const uint64_t start = (16 + uint64_t(d.header.size()) + 4095) / 4096 * 4096;
    const std::vector<uint8_t> zeros(4096, 0);
    s.update(zeros.data(), size_t(start - 16 - d.header.size()));
    uint64_t pos = 0;
    for (size_t i = 0; i < img.arrays.size(); ++i) {
        s.update(zeros.data(), size_t(offs[i] - pos));
        s.update(img.arrays[i].data.data(), img.arrays[i].data.size());
        pos = offs[i] + img.arrays[i].data.size();
    }
    d.sha = s.hex();
    d.bytes = start + pos;
    return d;
}
uint16_t tiny_f16(float x) {   // prefix_image_test.cpp f16(): exact for the tiny vector's values
    if (x == 0) return 0;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000, m = (u >> 13) & 0x3FF;
    const int e = int((u >> 23) & 255) - 127 + 15;
    return uint16_t(s | (uint32_t(e) << 10) | m);
}
PrefixImage tiny_image() {     // test_p0_prefix.py tiny_image() (= prefix_image_test.cpp tiny())
    PrefixImage t;
    const int32_t ids[5] = {1, 2, 3, 4, 5};
    t.meta = {{"position", "5"}, {"mpos", "0"}, {"nextn", "0"}, {"raw_rows", "5"}, {"raw_begin", "0"},
              {"tokens_sha256", prefix_tokens_sha256(ids, 5)}, {"producer", "test"}, {"layout", "prod-v1"}};
    auto& a = t.put("a", "f32", {2, 3});
    for (int i = 0; i < 6; ++i) { const float v = 0.5f * float(i); std::memcpy(a.data.data() + 4 * i, &v, 4); }
    auto& b = t.put("b/c", "f16", {4});
    const float bv[4] = {1, -2, 0.5f, 3};
    for (int i = 0; i < 4; ++i) { const uint16_t h = tiny_f16(bv[i]); std::memcpy(b.data.data() + 2 * i, &h, 2); }
    return t;
}

// ------------------------------------------------------------------------------------------------- synthetic payload
// make_vectors.py gen(): lowbias32(key + i * 0x9E3779B9 mod 2^32), key = fnv1a32(name) ^ (n * 0x9E3779B1 + ring * 0x85EBCA77).
uint32_t fnv1a32(const std::string& s) {
    uint32_t h = 0x811C9DC5u;
    for (unsigned char c : s) { h ^= c; h *= 0x01000193u; }
    return h;
}
uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
struct Gen {
    uint32_t key = 0;
    uint32_t at(uint64_t i) const { return mix32(key + uint32_t(i) * 0x9E3779B9u); }
};
Gen gen(const std::string& name, int64_t n, int ring) { return Gen{fnv1a32(name) ^ (uint32_t(n) * 0x9E3779B1u + uint32_t(ring) * 0x85EBCA77u)}; }
uint32_t f32_bits(uint32_t u) { return (u & 0x807FFFFFu) | 0x3F000000u; }
uint16_t f16_bits(uint32_t u) { return uint16_t((u & 0x83FFu) | 0x3800u); }
uint16_t bf16_bits(uint32_t u) { return uint16_t((u & 0x807Fu) | 0x3F00u); }

enum Map { kMapF32, kMapF16, kMapBF16 };
/// One array in the DLL's chunks (4 MiB / width elements, or `chunk` elements).  false when a chunk is refused.
bool emit_gen(EmitCollector& c, int kind, int L, uint64_t count, const Gen& g, Map map, uint64_t chunk) {
    const int type = map == kMapF32 ? kEmitF32 : map == kMapF16 ? kEmitF16 : kEmitBF16;
    const uint64_t width = map == kMapF32 ? 4 : 2, step = chunk ? chunk : kEmitChunkBytes / width;
    std::vector<uint8_t> host(size_t(std::min<uint64_t>(count, step) * width));
    for (uint64_t at = 0; at < count; at += step) {
        const uint64_t n = std::min<uint64_t>(count - at, step);
        for (uint64_t i = 0; i < n; ++i) {
            const uint32_t u = g.at(at + i);
            if (map == kMapF32) {
                const uint32_t b = f32_bits(u);
                std::memcpy(host.data() + 4 * i, &b, 4);
            } else {
                const uint16_t b = map == kMapF16 ? f16_bits(u) : bf16_bits(u);
                std::memcpy(host.data() + 2 * i, &b, 2);
            }
        }
        if (EmitCollector::emit(&c, kind, L, type, at, host.data(), n)) return false;
    }
    return true;
}
struct Stream {
    int64_t n = 0;
    int ring = 8;
    bool kv_in_place = false;
    uint64_t chunk = 0;                       // 0: the DLL's 4 MiB chunks
    bool reverse = false;                     // tail first, layers descending (another interleaving of the keys)
    std::function<bool(int, int)> keep;       // (kind, L) -> emit it; empty = all
};
Stream stream(int64_t n, int ring = 8, bool kv_in_place = false) {
    Stream s;
    s.n = n;
    s.ring = ring;
    s.kv_in_place = kv_in_place;
    return s;
}
/// export_method.inc for the synthetic state: per KDA layer 3, 4; per MLA layer (3, 7, .., 43, 45) 5, 8, 6, 7; then 1, 2, 10.
bool emit_stream(EmitCollector& c, const Stream& s) {
    std::vector<int> kda = kda_trunk_layers(), mla = mla_trunk_layers();
    mla.push_back(45);
    if (s.reverse) {
        std::reverse(kda.begin(), kda.end());
        std::reverse(mla.begin(), mla.end());
    }
    auto one = [&](int kind, int L, uint64_t count, const std::string& name, Map map) {
        if (s.keep && !s.keep(kind, L)) return true;
        return emit_gen(c, kind, L, count, gen(name, s.n, s.ring), map, s.chunk);
    };
    auto tail = [&]() {
        return one(kEmitHidden, -1, 4096, "hidden_previous", kMapBF16) && one(kEmitResidual, -1, 16384, "residual", kMapBF16) &&
               one(kEmitHead, -1, 154880, "logits", kMapF32);
    };
    if (s.reverse && !tail()) return false;
    for (int L : kda) {
        const std::string p = "kda/" + std::to_string(L) + "/";
        if (!one(kEmitState, L, uint64_t(64) * 128 * 128, p + "matrix", kMapF32) || !one(kEmitHistory, L, uint64_t(9) * 64 * 128, p + "history", kMapF32))
            return false;
    }
    for (int L : mla) {
        const std::string p = "mla/" + std::to_string(L) + "/";
        if (!s.kv_in_place && (!one(kEmitLatent, L, uint64_t(s.n) * 512, p + "latent", kMapF16) ||
                               !one(kEmitPool, L, uint64_t(s.n / 4) * 128, p + "pooled", kMapF16)))
            return false;
        if (!one(kEmitRawKey, L, uint64_t(s.ring) * 128, p + "raw_key", kMapF16) || !one(kEmitRawGate, L, uint64_t(s.ring) * 128, p + "raw_gate", kMapF16))
            return false;
    }
    return s.reverse || tail();
}
std::vector<int32_t> synthetic_ids(int64_t n) {   // make_vectors.py: np.arange(n) % 1000
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) v[size_t(i)] = int32_t(i % 1000);
    return v;
}
/// A full synthetic conversion; false + err when any step refuses.
bool convert_synthetic(const Stream& s, const ConvertOptions& o, PrefixImage& img, std::string& err) {
    EmitCollector c(s.n, o);
    if (!emit_stream(c, s)) { err = "refused: " + c.error(); return false; }
    const auto ids = synthetic_ids(s.n);
    return c.set_tokens(ids.data(), ids.size(), err) && c.finish(img, err);
}
uint32_t u32_at(const PrefixImage& img, const char* name, size_t i) {
    uint32_t u = 0;
    const PrefixArray* a = img.find(name);
    if (a && a->data.size() >= 4 * (i + 1)) std::memcpy(&u, a->data.data() + 4 * i, 4);
    return u;
}
uint32_t u16_at(const PrefixImage& img, const char* name, size_t i) {
    uint16_t u = 0;
    const PrefixArray* a = img.find(name);
    if (a && a->data.size() >= 2 * (i + 1)) std::memcpy(&u, a->data.data() + 2 * i, 2);
    return u;
}

struct Vec {
    const char* name;
    int64_t n;
    int ring;
    bool kv_in_place, extra;
    const char* sha;
    uint64_t bytes, header;
    size_t arrays;
};
// make_vectors.py convert_vectors(): Python convert() + prefix_image.write() of the same payload (whole-file sha256).
const Vec kVectors[] = {
    {"n37_r8", 37, 8, false, false, "d349130c4b8d073cfe47d6cf87da5038291d7ce8b7f845a4a26081ad544879d7", 153817088ull, 13703ull, 118},
    {"n40_r8", 40, 8, false, false, "52888f11cb53217ad208843be819674660d21751ad2c1efdd61448e42817f432", 153857024ull, 13715ull, 118},
    {"n3_r8", 3, 8, false, false, "7d7fdec66b8f903cbd26f0eebaf6a406b4bdfde5903a28ce8880d695c9674bb1", 153340928ull, 13616ull, 118},
    {"n4_r8", 4, 8, false, false, "9d87d5ecd8f6c642edea43c7b369c60e3a4ffcdb7bf649bdc2826378063d49a8", 153362432ull, 13664ull, 118},
    {"n41_r8256", 41, 8256, false, false, "ce3ba021f34669f79e261d8859910f91932425f8a90713ee0ff713f5cddeae9d", 153869312ull, 13715ull, 118},
    {"n41_r8_kvip", 41, 8, true, false, "ef070581623e4ebffd0fe8364e54b3c1043be562e8045cac26ae70d36af1a344", 153330688ull, 11062ull, 94},
    {"n40_r8_extra", 40, 8, false, true, "47de2162f34ea32e81217b771594875b727ccc8cde684ece1e958b8be26cc3a8", 153857024ull, 13722ull, 118},
};

// ------------------------------------------------------------------------------------------------- 1 + 2
void section_vectors(const std::string& vectors, const std::string& tmp) {
    std::printf("-- 1. writer layout\n");
    const auto t = image_file_digest(tiny_image());
    check(t.sha == "1bd07283240ad635f5568ad2bd5eb52f0f9d77050091ba0803f3a2a62b54ee02" && t.bytes == 4168,
          "tiny image hashed in prefix_image_write's layout == p0 tiny_vector.sha256 (4168 B)");
    std::printf("-- 2. synthetic vectors (Python convert_glmnext.convert + prefix_image.write)\n");
    for (const auto& v : kVectors) {
        ConvertOptions o;
        o.raw_ring = v.ring;
        o.kv_in_place = v.kv_in_place;
        if (v.extra) o.extra_meta = {{"case", "c2syn"}, {"producer", "gamma0-test"}};
        PrefixImage img;
        std::string err;
        const bool ok = convert_synthetic(stream(v.n, v.ring, v.kv_in_place), o, img, err);
        const FileDigest d = ok ? image_file_digest(img) : FileDigest{};
        check(ok && d.sha == v.sha && d.bytes == v.bytes && d.header.size() == v.header && img.arrays.size() == v.arrays,
              std::string(v.name) + ": image sha256 " + (ok ? d.sha.substr(0, 16) : err) + " == Python's (" + std::to_string(d.bytes) + " B, " +
                  std::to_string(img.arrays.size()) + " arrays)");
        std::string py;
        if (slurp(vectors + "/convert_" + v.name + ".header.txt", py)) {
            check(ok && py == d.header, std::string(v.name) + ": header text == vectors/convert_" + v.name + ".header.txt");
        } else {
            skip(std::string(v.name) + ": header text (vectors not found under " + vectors + ")");
        }
        if (ok && d.sha != v.sha && !tmp.empty()) spit(tmp + "/convert_" + v.name + ".cpp.header.txt", d.header);
        if (ok && !v.kv_in_place) {
            bool ignored = true;
            std::string e2;
            check(prefix_image_check_layout(img, convert_prefix_layout(), v.n, &ignored, e2) == v.n && !ignored,
                  std::string(v.name) + ": prefix_image_check_layout accepts it");
            uint64_t sum = 0;
            for (const auto& a : img.arrays) sum += a.data.size();
            check(sum == image_host_bytes(v.n, false), std::string(v.name) + ": image_host_bytes == the arrays' bytes");
        }
        if (!ok || std::string(v.name) != "n37_r8") continue;
        // spot checks against the payload formula (n 37, ring 8: raw rows = positions 29..36)
        check(u32_at(img, "kda/0/hist", size_t(1 * 3 + 2) * 8192 + 5 * 128 + 77) ==
                  f32_bits(gen("kda/0/history", 37, 8).at(uint64_t((2 * 3 + 1) * 64 + 5) * 128 + 77)),
              "hist: production [k][tap 2][h 5, d 77] == glmnext [tap 2][k][h 5][d 77] (axes swapped)");
        check(u32_at(img, "kda/44/state", 12345) == f32_bits(gen("kda/44/matrix", 37, 8).at(12345)), "state: copied, no transpose");
        check(u16_at(img, "mla/45/raw_gate", 3) == f16_bits(gen("mla/45/raw_gate", 37, 8).at(uint64_t(29 % 8) * 128 + 3)) &&
                  u16_at(img, "mla/3/raw_key", 7 * 128 + 127) == f16_bits(gen("mla/3/raw_key", 37, 8).at(uint64_t(36 % 8) * 128 + 127)),
              "raw tail: row i = position 29 + i read from ring row p % 8");
        check(u32_at(img, "hprev", 4095) == uint32_t(bf16_bits(gen("hidden_previous", 37, 8).at(4095))) << 16, "hprev: BF16 << 16 exactly");
        check(img.find("mla/43/latent") && img.find("mla/43/latent")->shape == std::vector<int64_t>({37, 512}) && img.find("mla/43/pooled") &&
                  img.find("mla/43/pooled")->shape == std::vector<int64_t>({9, 128}) && img.get("source_state_sha256", "x").empty() &&
                  img.get("residual") == "dropped" && img.get("mpos") == "37" && img.get("raw_begin") == "29",
              "latent [37,512], pooled [9,128], meta mpos 37, raw_begin 29, residual dropped, source_state_sha256 ''");
        {
            Stream r = stream(37, 8);
            r.reverse = true;
            PrefixImage other;
            std::string e3;
            check(convert_synthetic(r, ConvertOptions{}, other, e3) && image_file_digest(other).sha == v.sha,
                  "another key order (tail first, layers descending): the same image");
        }
        {
            Stream r = stream(37, 8);
            r.chunk = 1000;
            PrefixImage other;
            std::string e3;
            check(convert_synthetic(r, ConvertOptions{}, other, e3) && image_file_digest(other).sha == v.sha, "1000-element chunks: the same image");
        }
        {
            ConvertOptions off;
            off.check_layout = false;
            PrefixImage other;
            std::string e3;
            check(convert_synthetic(stream(37, 8), off, other, e3) && image_file_digest(other).sha == v.sha, "check_layout off: the same image");
        }
    }
    {   // ring 8256: positions 33..40 sit in ring rows 33..40
        PrefixImage img;
        std::string err;
        ConvertOptions o;
        o.raw_ring = 8256;
        check(convert_synthetic(stream(41, 8256), o, img, err) &&
                  u16_at(img, "mla/7/raw_key", 0) == f16_bits(gen("mla/7/raw_key", 41, 8256).at(uint64_t(33) * 128)),
              "ring 8256: raw row 0 = ring row 33");
    }
}

// ------------------------------------------------------------------------------------------------- 5. W239 pool
const Vec* vec_named(const char* name) {
    for (const auto& v : kVectors) if (std::string(v.name) == name) return &v;
    return nullptr;
}
/// Every byte of every array set to 0xFF (an F32 / F16 NaN pattern), then the arrays back into the pool.
void poison_and_recycle(PrefixImage& img, PrefixBufferPool& pool) {
    for (auto& a : img.arrays) if (!a.data.empty()) std::memset(a.data.data(), 0xFF, a.data.size());
    pool.recycle(img);
}
/// GLMNEXT-26 W239 build 5 Part 3: ConvertOptions{uninit_arrays, buffer_pool} gives the same image bytes as the default
/// path (Python's sha256) for growing and shrinking positions out of a pool whose buffers hold 0xFF from the start; an
/// unfinished collector gives its buffers back with size 0; a refused / incomplete / cancelled request leaves no 0xFF.
void section_pool() {
    std::printf("-- 5. W239 pooled + unzeroed arrays (STRATA_GLM_FAST_PREFILL_OPT bit 0)\n");
    PrefixBufferPool pool;
    {   // fill the pool once (n 41, the largest), then poison every byte
        ConvertOptions o;
        o.buffer_pool = &pool;
        o.uninit_arrays = true;
        PrefixImage img;
        std::string err;
        check(convert_synthetic(stream(41, 8), o, img, err) && img.arrays.size() == 118, "pool: first pooled conversion (n 41)");
        poison_and_recycle(img, pool);
        check(pool.bufs.size() == 118 && img.arrays.empty(), "pool: 118 buffers kept after recycle, image emptied");
        bool all_empty = true;
        for (const auto& kv : pool.bufs) all_empty = all_empty && kv.second.empty();
        check(all_empty, "pool: every kept buffer has size 0 (nothing readable)");
    }
    const char* order[] = {"n40_r8", "n3_r8", "n41_r8256", "n40_r8", "n37_r8", "n4_r8", "n40_r8_extra"};
    for (bool layout_check : {false, true}) {
        for (const char* name : order) {
            const Vec* v = vec_named(name);
            if (!v) { check(false, std::string("pool: vector ") + name); continue; }
            ConvertOptions o;
            o.raw_ring = v->ring;
            o.check_layout = layout_check;                // false: production's fast_convert_options
            o.buffer_pool = &pool;
            o.uninit_arrays = true;
            if (v->extra) o.extra_meta = {{"case", "c2syn"}, {"producer", "gamma0-test"}};
            const uint8_t* before = pool.bufs.count("mla/3/latent") ? pool.bufs["mla/3/latent"].data() : nullptr;
            const size_t cap_before = pool.bufs.count("mla/3/latent") ? pool.bufs["mla/3/latent"].capacity() : 0;
            PrefixImage img;
            std::string err;
            const bool ok = convert_synthetic(stream(v->n, v->ring), o, img, err);
            const FileDigest d = ok ? image_file_digest(img) : FileDigest{};
            const PrefixArray* lat = ok ? img.find("mla/3/latent") : nullptr;
            const bool reused = lat && before && cap_before >= lat->data.size() ? lat->data.data() == before : true;
            check(ok && d.sha == v->sha && d.bytes == v->bytes && reused,
                  std::string("pool (0xFF buffers, uninit, check_layout ") + (layout_check ? "1" : "0") + "): " + name + " sha256 " +
                      (ok ? d.sha.substr(0, 16) : err) + " == Python's" + (reused ? "" : " [buffer not reused]"));
            if (ok) poison_and_recycle(img, pool);
        }
    }
    {   // an incomplete export (the NextN layer never emitted): finish refuses, nothing handed out, buffers back with size 0
        Stream s = stream(40, 8);
        s.keep = [](int, int L) { return L != 45; };
        ConvertOptions o;
        o.buffer_pool = &pool;
        o.uninit_arrays = true;
        PrefixImage out;
        std::string err;
        {
            EmitCollector c(40, o);
            const bool emitted = emit_stream(c, s);
            const auto ids = synthetic_ids(40);
            const bool fin = c.set_tokens(ids.data(), ids.size(), err) && c.finish(out, err);
            check(emitted && !fin && out.arrays.empty(), "pool: incomplete export refused at finish, no image");
        }
        bool all_empty = pool.bufs.size() == 118;
        for (const auto& kv : pool.bufs) all_empty = all_empty && kv.second.empty();
        check(all_empty, "pool: the unfinished collector gave all 118 buffers back with size 0");
    }
    {   // a refused chunk (unknown kind) mid-stream, then destroyed
        ConvertOptions o;
        o.buffer_pool = &pool;
        o.uninit_arrays = true;
        {
            EmitCollector c(37, o);
            const uint32_t one = 0x3F800000u;
            check(c.receive(9, 3, kEmitF32, 0, &one, 1) == 1 && !c.error().empty(), "pool: refused chunk");
        }
        bool all_empty = pool.bufs.size() == 118;
        for (const auto& kv : pool.bufs) all_empty = all_empty && kv.second.empty();
        check(all_empty, "pool: refused collector gave its buffers back with size 0");
    }
    {   // after the failures: a full request still matches (no 0xFF left anywhere), with the layout check that scans finiteness
        const Vec* v = vec_named("n40_r8");
        ConvertOptions o;
        o.buffer_pool = &pool;
        o.uninit_arrays = true;
        PrefixImage img;
        std::string err;
        const bool ok = v && convert_synthetic(stream(40, 8), o, img, err);
        check(ok && image_file_digest(img).sha == v->sha, "pool: after refused / incomplete requests the next image == Python's");
        bool ignored = false;
        std::string e2;
        check(ok && prefix_image_check_layout(img, convert_prefix_layout(), 40, &ignored, e2) == 40, "pool: finite and complete (layout check)");
    }
    {   // zero_init through the pool (uninit_arrays false): the image matches and every reused buffer was cleared first
        const Vec* v = vec_named("n37_r8");
        ConvertOptions o;
        o.buffer_pool = &pool;
        o.uninit_arrays = false;
        PrefixImage img;
        std::string err;
        check(v && convert_synthetic(stream(37, 8), o, img, err) && image_file_digest(img).sha == v->sha, "pool, zeroed (uninit false): n37 == Python's");
    }
}

// ------------------------------------------------------------------------------------------------- 3. refusals
/// One chunk into a fresh collector of position n (one collector alive at a time: each holds the 146 MB KDA arrays).
int one_chunk(int64_t n, int kind, int L, int type, uint64_t offset, const void* data, uint64_t count, std::string& why) {
    EmitCollector c(n);
    const int rc = c.receive(kind, L, type, offset, data, count);
    why = c.error();
    return rc;
}

void section_refusals() {
    std::printf("-- 3. refusals (native_adapter.Collector) and finish rules\n");
    const uint8_t zeros[64] = {};
    const std::vector<uint8_t> logits(4 * 200, 0);
    std::string why;
    const bool unknown_kind = one_chunk(9, 9, -1, kEmitF32, 0, zeros, 1, why) == 1 && has(why, "unknown (kind 9, L -1)");
    check(unknown_kind, "unknown kind 9 -> " + why);
    check(one_chunk(9, kEmitState, 3, kEmitF32, 0, zeros, 1, why) == 1 && has(why, "unknown"), "kind 3 at the MLA layer 3 -> refused");
    check(one_chunk(9, kEmitState, 46, kEmitF32, 0, zeros, 1, why) == 1 && one_chunk(9, -1, -1, kEmitF32, 0, zeros, 1, why) == 1,
          "L 46 / kind -1 -> refused");
    check(one_chunk(9, kEmitState, 0, kEmitF16, 0, zeros, 1, why) == 1 && has(why, "type/order/bounds"), "F16 chunk for the F32 KDA state -> refused");
    {
        EmitCollector c(9);
        check(c.receive(kEmitHead, -1, kEmitF32, 0, logits.data(), 100) == 0 && c.receive(kEmitHead, -1, kEmitF32, 0, logits.data(), 100) == 1,
              "duplicate chunk (offset 0 twice) -> refused");
    }
    check(one_chunk(9, kEmitHead, -1, kEmitF32, 5, logits.data(), 10, why) == 1, "gap (offset 5 first) -> refused");
    {
        const std::vector<uint8_t> h(2 * 4097, 0);
        check(one_chunk(9, kEmitHidden, -1, kEmitBF16, 0, h.data(), 4097, why) == 1, "4,097 hidden elements (4,096) -> refused");
    }
    check(one_chunk(9, kEmitHead, -1, kEmitF32, 0, logits.data(), 0, why) == 1 && one_chunk(9, kEmitHead, -1, kEmitF32, 0, nullptr, 10, why) == 1,
          "empty chunk / null pointer -> refused");
    {   // n 4100: latent 2,099,200 elements, so a chunk can be > 4 MiB and still in range
        const std::vector<uint8_t> big(size_t(kEmitChunkBytes) + 2, 0);
        const bool refused = one_chunk(4100, kEmitLatent, 3, kEmitF16, 0, big.data(), kEmitChunkBytes / 2 + 1, why) == 1 && has(why, "chunk");
        check(refused && one_chunk(4100, kEmitLatent, 3, kEmitF16, 0, big.data(), kEmitChunkBytes / 2, why) == 0,
              "a 4 MiB + 2 B chunk -> refused, 4 MiB accepted");
    }
    {
        const uint32_t nan32 = 0x7FC00000u, inf32 = 0x7F800000u;
        const uint16_t inf16 = 0x7C00, nan_bf = 0x7FC0, max16 = 0x7BFF, max_bf = 0x7F7F;
        const bool nan_f32 = one_chunk(9, kEmitHead, -1, kEmitF32, 0, &nan32, 1, why) == 1 && has(why, "nonfinite");
        check(nan_f32 && one_chunk(9, kEmitState, 0, kEmitF32, 0, &inf32, 1, why) == 1 && one_chunk(9, kEmitLatent, 3, kEmitF16, 0, &inf16, 1, why) == 1 &&
                  one_chunk(9, kEmitHidden, -1, kEmitBF16, 0, &nan_bf, 1, why) == 1,
              "nonfinite F32 NaN / Inf, F16 Inf, BF16 NaN -> refused");
        EmitCollector e(9);
        check(e.receive(kEmitLatent, 3, kEmitF16, 0, &max16, 1) == 0 && e.receive(kEmitHidden, -1, kEmitBF16, 0, &max_bf, 1) == 0,
              "the largest finite F16 / BF16 accepted");
    }
    {
        EmitCollector c(9);
        c.receive(9, -1, kEmitF32, 0, zeros, 1);
        check(c.receive(kEmitHead, -1, kEmitF32, 0, logits.data(), 10) == 1 && has(c.error(), "kind 9"), "after a refusal every chunk is refused, the first reason stays");
    }
    auto full = [](int64_t n, const std::function<bool(int, int)>& keep, std::string& err, const ConvertOptions& o) {
        EmitCollector c(n, o);
        Stream s = stream(n, o.raw_ring, o.kv_in_place);
        s.keep = keep;
        const bool streamed = emit_stream(c, s);
        const auto ids = synthetic_ids(n);
        PrefixImage img;
        return streamed && c.set_tokens(ids.data(), ids.size(), err) && c.finish(img, err);
    };
    {
        std::string err;
        const bool refused = !full(9, [](int kind, int L) { return !(kind == kEmitHistory && L == 0); }, err, ConvertOptions{}) &&
                             has(err, "kind 4 L 0 has 0 of 73728");
        check(refused, "a missing target (kda/0 history) -> finish refuses: " + err);
    }
    {
        std::string err;
        const bool refused = !full(9, [](int, int L) { return L != 45; }, err, ConvertOptions{}) && has(err, "NextN (L45)");
        check(refused, "NextN missing -> finish refuses: " + err);
    }
    {
        EmitCollector c(9);
        PrefixImage img;
        std::string err;
        const auto ids = synthetic_ids(9);
        check(c.set_tokens(ids.data(), ids.size(), err) && !c.finish(img, err) && has(err, "nothing was emitted"), "nothing emitted -> refused");
    }
    {   // pos mismatch: the ids, and a DLL that exported 10 or 8 rows into a 9-token collector
        std::string err;
        PrefixImage img;
        {
            EmitCollector c(9);
            const bool streamed = emit_stream(c, stream(9));
            const auto ids8 = synthetic_ids(8);
            check(streamed && !c.set_tokens(ids8.data(), ids8.size(), err) && has(err, "pos mismatch"), "8 token ids for position 9 -> refused");
            check(!c.finish(img, err) && has(err, "tokens_sha256"), "finish without tokens -> refused");
        }
        {
            EmitCollector ten(9);
            check(!emit_stream(ten, stream(10)) && has(ten.error(), "type/order/bounds"), "10 latent rows into position 9 -> refused at the chunk");
        }
        {
            EmitCollector eight(9);
            const auto ids9 = synthetic_ids(9);
            const bool refused = emit_stream(eight, stream(8)) && eight.set_tokens(ids9.data(), ids9.size(), err) && !eight.finish(img, err) &&
                                 has(err, "kind 5 L 3 has 4096 of 4608");
            check(refused, "8 latent rows for position 9 -> finish refuses: " + err);
        }
    }
    {   // kv_in_place
        ConvertOptions o;
        o.kv_in_place = true;
        bool latent_refused = false, pool_refused = false;
        {
            EmitCollector a(9, o);
            latent_refused = a.receive(kEmitLatent, 3, kEmitF16, 0, zeros, 1) == 1 && has(a.error(), "kv_in_place");
        }
        {
            EmitCollector b(9, o);
            pool_refused = b.receive(kEmitPool, 45, kEmitF16, 0, zeros, 1) == 1;
        }
        check(latent_refused && pool_refused, "kv_in_place: kind 5 / 8 -> refused");
        EmitCollector c(41, o);
        PrefixImage img;
        std::string err;
        const auto ids = synthetic_ids(41);
        const bool ok = emit_stream(c, stream(41, 8, true)) && c.set_tokens(ids.data(), ids.size(), err) && c.finish(img, err);
        bool ignored = false;
        std::string e2;
        check(ok && !img.find("mla/3/latent") && !img.find("mla/45/pooled") && img.find("mla/45/raw_key") && img.get("kv_in_place") == "1" &&
                  check_kv_in_place_layout(img, convert_prefix_layout(), 41, &ignored, e2) == 41 &&
                  prefix_image_check_layout(img, convert_prefix_layout(), 41, &ignored, e2) < 0,
              "kv_in_place image: no latent / pooled, meta kv_in_place 1, check_kv_in_place_layout ok, prefix_image_check_layout refuses");
        check(image_host_bytes(41, true) < image_host_bytes(41, false), "image_host_bytes(kv_in_place) is smaller");
        // the in-place check classifies first and checks byte counts before finiteness
        if (ok) {
            const PrefixLayout lay = convert_prefix_layout();
            auto refused = [&](const PrefixImage& m, const std::string& label, const char* want) {
                for (bool cf : {true, false}) {
                    std::string e;
                    bool ig = false;
                    const bool r = check_kv_in_place_layout(m, lay, 41, &ig, e, cf) < 0 && (!want || has(e, want));
                    check(r, "kv_in_place refuses " + label + (cf ? " (check_finite=true): " : " (check_finite=false): ") + e);
                }
            };
            PrefixImageFormatInfo fi;
            std::string e;
            check(prefix_image_classify(img, fi, e) && fi.format == PrefixImageFormat::KvInPlace, "classify: the sink's kv_in_place image");
            { PrefixImage m = img; m.meta.emplace_back("kv_cache_quant", "q8"); m.meta.emplace_back("latent_row_bytes", "544");
              m.meta.emplace_back("latent_format", "kvq-g32-f16scale-v1"); refused(m, "native keys + kv_in_place", "native");
              std::string e3; bool ig = false;
              check(prefix_image_check_layout(m, lay, 41, &ig, e3) < 0, "native + kv_in_place refused by prefix_image_check_layout too"); }
            { PrefixImage m = img; m.meta.emplace_back("kv_cache_quant", "q8"); refused(m, "a partial native tag + kv_in_place", "partial"); }
            { PrefixImage m = img; m.meta.emplace_back("kv_in_place", "1"); refused(m, "duplicate kv_in_place", "duplicate"); }
            { PrefixImage m = img; m.set("kv_in_place", "0"); refused(m, "kv_in_place 0", nullptr); }
            { PrefixImage m = img;
              auto it = std::find_if(m.arrays.begin(), m.arrays.end(), [](const PrefixArray& a) { return a.name == "mla/45/raw_gate"; });
              m.arrays.erase(it);
              m.arrays.push_back(*m.find("mla/45/raw_key"));
              refused(m, "a duplicate array in place of a missing one", "duplicate"); }
            { PrefixImage m = img; const_cast<PrefixArray*>(m.find("mla/45/raw_key"))->data.pop_back();
              refused(m, "a short payload", "bytes of"); }
            { PrefixImage m = img; const_cast<PrefixArray*>(m.find("hprev"))->data.resize(8);
              refused(m, "a short f32 payload (hprev)", "bytes of"); }
            { std::string e3; bool ig = false;
              check(check_kv_in_place_layout(img, lay, 41, &ig, e3, false) == 41, "the sink's kv_in_place image still passes (check_finite=false)"); }
        }
    }
    {
        EmitCollector c(41);
        check(!emit_stream(c, stream(41, 8256)) && has(c.error(), "kind 6"), "a ring of 8256 rows into the DLL's 8-row ring -> refused");
    }
    {
        EmitCollector c(9);
        PrefixImage img, again;
        std::string err;
        const auto ids = synthetic_ids(9);
        const bool ok = emit_stream(c, stream(9)) && c.set_tokens(ids.data(), ids.size(), err) && c.finish(img, err);
        check(ok && c.receive(kEmitHead, -1, kEmitF32, 0, logits.data(), 1) == 1 && !c.finish(again, err), "after finish: receive and finish refuse");
    }
    {
        ConvertOptions r6, r10;
        r6.raw_ring = 6;
        r10.raw_ring = 10;
        check(throws([] { EmitCollector c(0); (void)c; }) && throws([] { EmitCollector c(262145); (void)c; }) &&
                  throws([&] { EmitCollector c(9, r6); (void)c; }) && throws([&] { EmitCollector c(9, r10); (void)c; }) &&
                  !throws([] { EmitCollector c(1); (void)c; }),
              "constructor: position 0 / 262145, ring 6 / 10 -> refused; position 1 accepted");
    }
    {
        EmitCollector c(9);
        std::string err;
        check(!c.set_tokens_sha256("ABC", err) && c.set_tokens_sha256(std::string(64, 'a'), err), "set_tokens_sha256: 64 lowercase hex only");
    }
    check(EmitCollector::emit(nullptr, kEmitHead, -1, kEmitF32, 0, zeros, 1) == 1, "emit with a null user -> refused");
}

// ------------------------------------------------------------------------------------------------- 4. golden
struct HandoffRec {
    std::string name, dtype, sha256;
    std::vector<int64_t> shape;
    uint64_t offset = 0, bytes = 0, elements = 0;
};
/// convert_glmnext.read_glmnext's checks of prefix.json (the payload's are done while streaming).
bool read_manifest(const std::string& path, int64_t& position, std::vector<HandoffRec>& recs, std::string& err) {
    std::string text;
    if (!slurp(path, text)) { err = "cannot read " + path; return false; }
    try {
        const auto v = json::parse(text);
        if (json::as_string(v.at("schema")) != kSourceSchema) { err = "source schema"; return false; }
        position = json::as_int64(v.at("position"));
        if (position != json::as_int64(v.at("nextn_position")) || position < 1) { err = "source position / nextn_position"; return false; }
        if (const json::Value* p = v.find("pending"))
            if (p->kind != json::Value::Array || !p->items.empty()) { err = "source has a pending token"; return false; }
        std::set<std::string> names;
        uint64_t offset = 0;
        for (const auto& r : v.at("arrays").items) {
            HandoffRec h;
            h.name = json::as_string(r.at("name"));
            h.dtype = json::as_string(r.at("dtype"));
            h.sha256 = json::as_string(r.at("sha256"));
            h.elements = 1;
            for (const auto& d : r.at("shape").items) {
                const int64_t x = json::as_int64(d);
                if (x <= 0) { err = "source array shape " + h.name; return false; }
                h.shape.push_back(x);
                h.elements *= uint64_t(x);
            }
            const uint64_t item = h.dtype == "<f4" ? 4 : h.dtype == "<f2" ? 2 : 0;
            h.offset = uint64_t(json::as_int64(r.at("offset")));
            h.bytes = uint64_t(json::as_int64(r.at("bytes")));
            if (!item || h.shape.empty() || h.offset != offset || h.bytes != h.elements * item || !names.insert(h.name).second) {
                err = "source array type/shape/offset/size/duplicate " + h.name;
                return false;
            }
            offset += h.bytes;
            recs.push_back(h);
        }
        if (offset != uint64_t(json::as_int64(v.at("bytes")))) { err = "source trailing/missing bytes"; return false; }
    } catch (const std::exception& e) {
        err = std::string("prefix.json: ") + e.what();
        return false;
    }
    return true;
}
struct Route {
    int kind = 0, L = -1, type = 0;
    uint64_t emit = 0;          // elements sent; the rest of the array must be zero (rows past n of latent / pooled)
    bool from_f32_bf16 = false; // hidden_previous / residual: FP32 widened from BF16 in the handoff -> BF16 emit
};
/// The (kind, L) a handoff array came from (native_adapter.Collector targets; state_io names).
bool route_of(const HandoffRec& r, int64_t n, Route& out, std::string& err) {
    const auto parts = detail::split(r.name, '/');
    Route rt;
    if (parts.size() == 3 && parts[0] == "kda" && r.dtype == "<f4") {
        rt.L = int(detail::py_int(parts[1]));
        rt.kind = parts[2] == "matrix" ? kEmitState : parts[2] == "history" ? kEmitHistory : 0;
        rt.type = kEmitF32;
        rt.emit = r.elements;
    } else if (parts.size() == 3 && parts[0] == "mla" && r.dtype == "<f2" && r.shape.size() == 2) {
        rt.L = int(detail::py_int(parts[1]));
        rt.type = kEmitF16;
        if (parts[2] == "latent" && r.shape[0] >= n && r.shape[1] == 512) { rt.kind = kEmitLatent; rt.emit = uint64_t(n) * 512; }
        else if (parts[2] == "pooled" && r.shape[0] >= n / 4 && r.shape[1] == 128) { rt.kind = kEmitPool; rt.emit = uint64_t(n / 4) * 128; }
        else if (parts[2] == "raw_key" && r.shape[1] == 128) { rt.kind = kEmitRawKey; rt.emit = r.elements; }
        else if (parts[2] == "raw_gate" && r.shape[1] == 128) { rt.kind = kEmitRawGate; rt.emit = r.elements; }
    } else if ((r.name == "hidden_previous" || r.name == "residual") && r.dtype == "<f4") {
        rt.kind = r.name == "residual" ? kEmitResidual : kEmitHidden;
        rt.type = kEmitBF16;
        rt.emit = r.elements;
        rt.from_f32_bf16 = true;
    }
    if (!rt.kind) { err = "handoff array without an emit kind: " + r.name; return false; }
    out = rt;
    return true;
}
/// Streams state.bin (4 MiB pieces = the DLL's chunk for both widths), checks every array's sha256, emits it.
bool replay_state(const std::string& path, int64_t n, const std::vector<HandoffRec>& recs, EmitCollector& c, std::string& whole, std::string& err) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    PrefixSha256 all;
    std::vector<char> buf(static_cast<size_t>(kEmitChunkBytes));
    std::vector<uint16_t> bf;
    for (const auto& r : recs) {
        Route rt;
        if (!route_of(r, n, rt, err)) return false;
        const uint64_t item = r.dtype == "<f4" ? 4 : 2;
        PrefixSha256 one;
        for (uint64_t done = 0; done < r.bytes;) {
            const uint64_t take = std::min<uint64_t>(r.bytes - done, kEmitChunkBytes);
            f.read(buf.data(), std::streamsize(take));
            if (uint64_t(f.gcount()) != take) { err = "short state.bin at " + r.name; return false; }
            one.update(buf.data(), size_t(take));
            all.update(buf.data(), size_t(take));
            const uint64_t first = done / item, count = take / item, end = std::min<uint64_t>(first + count, rt.emit);
            if (end > first) {
                const uint64_t k = end - first;
                int rc;
                if (rt.from_f32_bf16) {
                    bf.resize(size_t(k));
                    for (uint64_t i = 0; i < k; ++i) {
                        uint32_t u;
                        std::memcpy(&u, buf.data() + 4 * i, 4);
                        if (u & 0xFFFFu) { err = r.name + " is not BF16-exact (the Collector widens BF16)"; return false; }
                        bf[size_t(i)] = uint16_t(u >> 16);
                    }
                    rc = EmitCollector::emit(&c, rt.kind, rt.L, rt.type, first, bf.data(), k);
                } else {
                    rc = EmitCollector::emit(&c, rt.kind, rt.L, rt.type, first, buf.data(), k);
                }
                if (rc) { err = "the collector refused " + r.name + ": " + c.error(); return false; }
            }
            for (uint64_t b = (std::max<uint64_t>(first, rt.emit) - first) * item; b < take; ++b)
                if (buf[size_t(b)]) { err = r.name + ": nonzero bytes past the emitted rows"; return false; }
            done += take;
        }
        if (one.hex() != r.sha256) { err = "sha256 mismatch " + r.name; return false; }
    }
    char extra;
    f.read(&extra, 1);
    if (f.gcount() != 0) { err = "state.bin has trailing bytes"; return false; }
    whole = all.hex();
    return true;
}
struct P0Array {
    std::string name, dtype, dims, sha;
    uint64_t offset = 0, bytes = 0;
};
bool parse_array_line(const std::string& line, P0Array& a) {
    const auto f = detail::split(line.substr(6), ' ');
    if (f.size() != 6) return false;
    a.name = f[0];
    a.dtype = f[1];
    a.dims = f[2];
    a.offset = uint64_t(detail::py_int(f[3]));
    a.bytes = uint64_t(detail::py_int(f[4]));
    a.sha = f[5];
    return true;
}
/// The p0img header (16 + H bytes) and, unless `payload` is false, the payload streamed against it.
bool read_p0img(const std::string& path, bool payload, std::vector<std::pair<std::string, std::string>>& meta, std::vector<P0Array>& arrays,
                std::string& err) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    char head[16];
    f.read(head, 16);
    if (f.gcount() != 16 || std::memcmp(head, kPrefixMagic, 8)) { err = "p0img magic"; return false; }
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | uint8_t(head[8 + i]);
    if (hlen < 1 || hlen > (uint64_t(1) << 20)) { err = "p0img header length"; return false; }
    std::string header(size_t(hlen), '\0');
    f.read(&header[0], std::streamsize(hlen));
    if (uint64_t(f.gcount()) != hlen || header.back() != '\n') { err = "p0img header"; return false; }
    const auto lines = detail::split(header.substr(0, header.size() - 1), '\n');
    if (lines.empty() || lines[0] != std::string("schema ") + kPrefixSchema) { err = "p0img schema"; return false; }
    for (size_t i = 1; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        if (l.compare(0, 5, "meta ") == 0) {
            const size_t sp = l.find(' ', 5);
            if (sp == std::string::npos) { err = "p0img meta line"; return false; }
            meta.emplace_back(l.substr(5, sp - 5), l.substr(sp + 1));
        } else if (l.compare(0, 6, "array ") == 0) {
            P0Array a;
            if (!parse_array_line(l, a)) { err = "p0img array line"; return false; }
            arrays.push_back(a);
        } else {
            err = "p0img header line";
            return false;
        }
    }
    if (!payload) return true;
    const uint64_t start = (16 + hlen + 4095) / 4096 * 4096;
    std::vector<char> buf(static_cast<size_t>(kEmitChunkBytes));
    auto zeros = [&](uint64_t n) {
        while (n) {
            const uint64_t k = std::min<uint64_t>(n, buf.size());
            f.read(buf.data(), std::streamsize(k));
            if (uint64_t(f.gcount()) != k) return false;
            for (uint64_t i = 0; i < k; ++i)
                if (buf[size_t(i)]) return false;
            n -= k;
        }
        return true;
    };
    if (!zeros(start - 16 - hlen)) { err = "p0img header padding"; return false; }
    uint64_t at = 0;
    for (const auto& a : arrays) {
        if (a.offset < at || !zeros(a.offset - at)) { err = "p0img array padding " + a.name; return false; }
        PrefixSha256 s;
        for (uint64_t done = 0; done < a.bytes;) {
            const uint64_t k = std::min<uint64_t>(a.bytes - done, buf.size());
            f.read(buf.data(), std::streamsize(k));
            if (uint64_t(f.gcount()) != k) { err = "p0img short payload " + a.name; return false; }
            s.update(buf.data(), size_t(k));
            done += k;
        }
        if (s.hex() != a.sha) { err = "p0img payload sha256 " + a.name; return false; }
        at = a.offset + a.bytes;
    }
    char extra;
    f.read(&extra, 1);
    if (f.gcount() != 0) { err = "p0img trailing bytes"; return false; }
    return true;
}
std::string meta_of(const std::vector<std::pair<std::string, std::string>>& meta, const std::string& key) {
    for (const auto& kv : meta)
        if (kv.first == key) return kv.second;
    return "<absent>";
}
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void section_golden(const std::string& golden, const std::vector<std::string>& cases, bool payload) {
    std::printf("-- 4. golden handoffs -> emit -> image vs image.p0img (%s)\n", golden.c_str());
    for (const auto& c : cases) {
        const std::string e1 = golden + "/p/" + c + "/e1";
        std::string err;
        int64_t n = 0;
        std::vector<HandoffRec> recs;
        if (!read_manifest(e1 + "/handoff/prefix.json", n, recs, err)) { check(false, c + ": prefix.json " + err); continue; }
        int ring = 0;
        for (const auto& r : recs)
            if (r.name.size() > 8 && r.name.compare(r.name.size() - 8, 8, "/raw_key") == 0 && r.shape.size() == 2) { ring = int(r.shape[0]); break; }
        std::string tokens_text, logits;
        std::vector<int32_t> ids;
        try {
            if (!slurp(e1 + "/tokens.json", tokens_text)) throw std::runtime_error("cannot read tokens.json");
            const json::Value tokens = json::parse(tokens_text);
            for (const auto& t : tokens.items) ids.push_back(int32_t(json::as_int64(t)));
        } catch (const std::exception& e) {
            check(false, c + ": tokens.json " + e.what());
            continue;
        }
        if (!slurp(e1 + "/logits.f32", logits) || logits.size() != size_t(kVocab) * 4) { check(false, c + ": logits.f32 (619,520 B)"); continue; }
        PrefixImage img;
        std::string whole;
        double replay_ms = 0, finish_ms = 0;
        bool ok = false;
        try {
            ConvertOptions o;
            o.raw_ring = ring;
            EmitCollector col(n, o);
            const auto t0 = std::chrono::steady_clock::now();
            ok = replay_state(e1 + "/handoff/state.bin", n, recs, col, whole, err) &&
                 EmitCollector::emit(&col, kEmitHead, -1, kEmitF32, 0, logits.data(), uint64_t(kVocab)) == 0;
            if (!ok && err.empty()) err = "logits refused: " + col.error();
            replay_ms = ms_since(t0);
            const auto t1 = std::chrono::steady_clock::now();
            ok = ok && col.set_tokens(ids.data(), ids.size(), err) && col.finish(img, err);
            finish_ms = ms_since(t1);
        } catch (const std::exception& e) {
            ok = false;
            err = e.what();
        }
        check(ok, c + ": handoff (n " + std::to_string(n) + ", ring " + std::to_string(ring) + ", " + std::to_string(recs.size()) +
                      " arrays, sha256 each) replayed as emits and converted " + (ok ? "" : err));
        if (!ok) continue;
        std::printf("     %s: replay + collect %.0f ms, finish (raw tail, meta, layout check) %.0f ms\n", c.c_str(), replay_ms, finish_ms);
        std::string result;
        if (slurp(e1 + "/e1_result.json", result)) {
            try {
                const auto r = json::parse(result);
                check(json::as_string(r.at("ids_sha256")) == img.get("tokens_sha256") &&
                          json::as_string(r.at("logits_sha256")) == prefix_sha256(logits.data(), logits.size()) &&
                          json::as_string(r.at("handoff_state_sha256")) == whole,
                      c + ": e1_result.json ids / logits / state.bin sha256 == what was replayed");
            } catch (const std::exception& e) {
                check(false, c + ": e1_result.json " + e.what());
            }
        } else {
            skip(c + ": e1_result.json");
        }
        std::vector<std::pair<std::string, std::string>> gmeta;
        std::vector<P0Array> garrays;
        const auto t2 = std::chrono::steady_clock::now();
        const bool have_p0 = read_p0img(e1 + "/image.p0img", payload, gmeta, garrays, err);
        check(have_p0, c + ": image.p0img header" + (payload ? " + payload streamed against it" : "") + (have_p0 ? "" : ": " + err));
        if (!have_p0) continue;
        if (payload) std::printf("     %s: p0img payload hashed in %.0f ms\n", c.c_str(), ms_since(t2));
        std::vector<P0Array> mine;
        for (const auto& line : detail::split(image_header(img), '\n')) {
            P0Array a;
            if (line.compare(0, 6, "array ") == 0 && parse_array_line(line, a)) mine.push_back(a);
        }
        size_t same = 0, differ = 0, lines_same = 0;
        std::string first_diff;
        std::map<std::string, const P0Array*> gmap;
        for (const auto& a : garrays) gmap[a.name] = &a;
        for (size_t i = 0; i < mine.size(); ++i) {
            const auto it = gmap.find(mine[i].name);
            const bool eq = it != gmap.end() && it->second->dtype == mine[i].dtype && it->second->dims == mine[i].dims &&
                            it->second->bytes == mine[i].bytes && it->second->sha == mine[i].sha;
            if (eq) ++same;
            else { ++differ; if (first_diff.empty()) first_diff = mine[i].name; }
            if (i < garrays.size() && garrays[i].name == mine[i].name && garrays[i].offset == mine[i].offset && eq) ++lines_same;
        }
        check(mine.size() == garrays.size() && same == garrays.size() && !differ,
              c + ": arrays (set, dtype, shape, bytes, sha256) == image.p0img: " + std::to_string(same) + " / " + std::to_string(garrays.size()) +
                  (first_diff.empty() ? std::string() : ", first difference " + first_diff));
        check(lines_same == garrays.size(), c + ": array order and offsets == image.p0img (" + std::to_string(lines_same) + " lines)");
        bool core = true;
        std::string core_text;
        for (const char* k : {"position", "mpos", "nextn", "raw_rows", "raw_begin", "layout", "tokens_sha256"}) {
            const bool eq = meta_of(gmeta, k) == img.get(k, "<absent>");
            core = core && eq;
            if (!eq) core_text += std::string(" ") + k;
        }
        check(core && img.get("position") == std::to_string(n), c + ": core meta (position mpos nextn raw_rows raw_begin layout tokens_sha256) == image.p0img" + core_text);
        std::string extra_keys, differing;
        for (const auto& kv : gmeta) {
            const std::string mineval = img.get(kv.first, "<absent>");
            if (mineval == "<absent>") extra_keys += " " + kv.first;
            else if (mineval != kv.second) differing += " " + kv.first;
        }
        std::printf("     %s: p0img meta keys not made in memory:%s; same key, other value:%s\n", c.c_str(),
                    extra_keys.empty() ? " -" : extra_keys.c_str(), differing.empty() ? " -" : differing.c_str());
    }
}
}  // namespace

// ------------------------------------------------------------------------------------------------- 6. W245 SWAR
/// W245 build 6a C1 (W244 S2, gate H2): all_finite_swar == all_finite_scalar.  F16 / BF16: every one of the 65,536
/// patterns alone, x4 in one word, and at each position of 8- and 11-element arrays (both word lanes, every tail slot)
/// at byte offsets 0..7; the edge values of F32 / F16 / BF16 at each position of arrays of 0..67 elements at offsets
/// 0..7 (NaN guards on both sides prove the read range); random words; EmitCollector with fast_finite_swar true vs
/// false: the same images (== Python's) and the same refusals.  The 1 GiB F16 timing is information only.
void section_finite_swar() {
    std::printf("-- 6. W245 build 6a C1: SWAR finiteness == scalar\n");
    struct T16 { int type; const char* name; uint16_t one, mask; };
    const T16 t16[] = {{kEmitF16, "F16", 0x3C00, 0x7C00}, {kEmitBF16, "BF16", 0x3F80, 0x7F80}};
    for (const T16& t : t16) {
        uint64_t calls = 0, mismatch = 0, nonfinite = 0, def_mismatch = 0;
        std::vector<uint8_t> buf(2 * 11 + 16);
        auto cmp = [&](const uint8_t* p, uint64_t count) {
            ++calls;
            if (all_finite_swar(t.type, p, count) != all_finite_scalar(t.type, p, count)) ++mismatch;
        };
        for (uint32_t h = 0; h < 65536; ++h) {
            const uint16_t v = uint16_t(h);
            const bool fin = (v & t.mask) != t.mask;
            nonfinite += fin ? 0 : 1;
            if (all_finite_scalar(t.type, reinterpret_cast<const uint8_t*>(&v), 1) != fin) ++def_mismatch;
            cmp(reinterpret_cast<const uint8_t*>(&v), 1);
            const uint16_t four[4] = {v, v, v, v};
            cmp(reinterpret_cast<const uint8_t*>(four), 4);
            for (uint64_t len : {uint64_t(8), uint64_t(11)})
                for (uint64_t pos = 0; pos < len; ++pos) {
                    const size_t off = size_t((h + pos) & 7u);         // every byte offset 0..7 across the patterns
                    for (uint64_t i = 0; i < len; ++i) std::memcpy(buf.data() + off + 2 * i, i == pos ? &v : &t.one, 2);
                    cmp(buf.data() + off, len);
                }
        }
        const uint64_t want_nonfinite = t.type == kEmitF16 ? 2048 : 256;   // 2 signs x 2^10 / 2^7 mantissas
        check(mismatch == 0 && def_mismatch == 0 && nonfinite == want_nonfinite,
              std::string("SWAR ") + t.name + ": all 65,536 patterns, " + std::to_string(calls) + " compares, " + std::to_string(mismatch) +
                  " mismatches, scalar == definition, " + std::to_string(nonfinite) + " nonfinite patterns (want " +
                  std::to_string(want_nonfinite) + ")");
    }
    {   // edge values on the length / offset / position grid, with NaN guards just outside the array
        struct TV { int type; const char* name; unsigned width; std::vector<uint32_t> vals; uint32_t one, guard; };
        const TV tv[] = {
            {kEmitF32, "F32", 4,
             {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u, 0x80800000u, 0x7F7FFFFFu,
              0xFF7FFFFFu, 0x3F800000u, 0x7F800000u, 0xFF800000u, 0x7F800001u, 0x7FBFFFFFu, 0x7FC00000u, 0xFFC00000u, 0xFFFFFFFFu,
              0x7FFFFFFFu, 0xFF800001u},
             0x3F800000u, 0x7FC00000u},
            {kEmitF16, "F16", 2, {0x0000, 0x8000, 0x0001, 0x03FF, 0x83FF, 0x0400, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7C01, 0x7E00, 0xFFFF},
             0x3C00, 0x7E00},
            {kEmitBF16, "BF16", 2, {0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7F81, 0x7FC0, 0xFFFF},
             0x3F80, 0x7FC0},
        };
        for (const TV& t : tv) {
            uint64_t calls = 0, mismatch = 0, guard_bad = 0;
            std::vector<uint8_t> buf(size_t(t.width) * 70 + 32);
            auto put = [&](size_t at, uint32_t v) { std::memcpy(buf.data() + at, &v, t.width); };   // little endian: the low bytes
            for (uint64_t len = 0; len <= 67; ++len)
                for (size_t off = 0; off < 8; ++off) {
                    const size_t base = 8 + off;                     // a guard element sits just below the array
                    put(base - t.width, t.guard);
                    for (uint64_t i = 0; i < len; ++i) put(base + t.width * i, t.one);
                    put(base + t.width * len, t.guard);              // and one just above it
                    ++calls;
                    const bool s0 = all_finite_swar(t.type, buf.data() + base, len);
                    if (s0 != all_finite_scalar(t.type, buf.data() + base, len)) ++mismatch;
                    if (!s0) ++guard_bad;                            // all finite inside: a guard was read
                    for (uint64_t pos = 0; pos < len; ++pos) {
                        for (uint32_t v : t.vals) {
                            put(base + t.width * pos, v);
                            ++calls;
                            if (all_finite_swar(t.type, buf.data() + base, len) != all_finite_scalar(t.type, buf.data() + base, len)) ++mismatch;
                        }
                        put(base + t.width * pos, t.one);
                    }
                }
            check(mismatch == 0 && guard_bad == 0,
                  std::string("SWAR ") + t.name + ": " + std::to_string(t.vals.size()) + " edge values x every position x lengths 0..67 x offsets 0..7, " +
                      std::to_string(calls) + " compares, " + std::to_string(mismatch) + " mismatches, guards never read");
        }
        const uint32_t pairs[][2] = {{0x7FC00000u, 0x7F7FFFFFu}, {0x7F7FFFFFu, 0x7F800000u}, {0xFFFFFFFFu, 0xFFFFFFFFu}, {0x80000000u, 0x7F7FFFFFu}};
        int agree = 0;
        for (const auto& pr : pairs)
            agree += all_finite_swar(kEmitF32, reinterpret_cast<const uint8_t*>(pr), 2) ==
                     all_finite_scalar(kEmitF32, reinterpret_cast<const uint8_t*>(pr), 2);
        check(agree == 4 && !all_finite_swar(kEmitF32, reinterpret_cast<const uint8_t*>(pairs[0]), 2) &&
                  all_finite_swar(kEmitF32, reinterpret_cast<const uint8_t*>(pairs[3]), 2),
              "SWAR F32: adjacent lanes {NaN, max} {max, Inf} {NaN, NaN} {-0, FLT_MAX}");
    }
    {   // random words (xorshift64), lengths 1..40, offsets 0..7, all three types; half the buffers made finite
        uint64_t x = 0x9E3779B97F4A7C15ull, calls = 0, mismatch = 0, nonfinite = 0;
        auto next = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
        std::vector<uint8_t> buf(8 * 48);
        for (int r = 0; r < 200000; ++r) {
            for (size_t i = 0; i < buf.size(); i += 8) { const uint64_t w = next(); std::memcpy(buf.data() + i, &w, 8); }
            const int type = r % 3 == 0 ? kEmitF32 : r % 3 == 1 ? kEmitF16 : kEmitBF16;
            const unsigned width = type == kEmitF32 ? 4 : 2;
            const uint64_t len = 1 + next() % 40;
            const size_t off = size_t(next() & 7u);
            if (r & 8)   // bit 30 (F32) / bit 14 (F16, BF16) cleared in every element: no exponent is all ones
                for (uint64_t i = 0; i < len; ++i) buf[off + width * i + width - 1] &= 0xBF;
            ++calls;
            const bool s = all_finite_swar(type, buf.data() + off, len);
            nonfinite += s ? 0 : 1;
            if (s != all_finite_scalar(type, buf.data() + off, len)) ++mismatch;
        }
        check(mismatch == 0 && nonfinite > 0 && nonfinite < calls,
              "SWAR random: " + std::to_string(calls) + " buffers, " + std::to_string(nonfinite) + " nonfinite, " + std::to_string(mismatch) + " mismatches");
    }
    {   // EmitCollector: fast_finite_swar true vs false, every synthetic vector
        for (const auto& v : kVectors) {
            std::string sha[2], err;
            bool ok[2] = {false, false};
            for (int sw = 0; sw < 2; ++sw) {
                ConvertOptions o;
                o.raw_ring = v.ring;
                o.kv_in_place = v.kv_in_place;
                if (v.extra) o.extra_meta = {{"case", "c2syn"}, {"producer", "gamma0-test"}};
                o.fast_finite_swar = sw == 1;
                PrefixImage img;
                ok[sw] = convert_synthetic(stream(v.n, v.ring, v.kv_in_place), o, img, err);
                if (ok[sw]) sha[sw] = image_file_digest(img).sha;
            }
            check(ok[0] && ok[1] && sha[0] == sha[1] && sha[1] == v.sha,
                  std::string(v.name) + ": fast_finite_swar 1 image sha256 == 0's == Python's (" + sha[1].substr(0, 16) + ")");
        }
        // refusals: a nonfinite element first / middle / last (or none) of a chunk, at unaligned starts, F32 / F16 / BF16
        struct R { int kind, L, type; unsigned width; uint32_t bad, one; uint64_t count; };
        const R rs[] = {{kEmitHead, -1, kEmitF32, 4, 0x7FC00000u, 0x3F800000u, 37}, {kEmitState, 0, kEmitF32, 4, 0xFF800000u, 0x3F800000u, 64},
                        {kEmitLatent, 3, kEmitF16, 2, 0x7C00u, 0x3C00u, 37},       {kEmitLatent, 3, kEmitF16, 2, 0xFE01u, 0x3C00u, 64},
                        {kEmitHidden, -1, kEmitBF16, 2, 0x7FC0u, 0x3F80u, 37},     {kEmitResidual, -1, kEmitBF16, 2, 0xFF80u, 0x3F80u, 64}};
        uint64_t cases = 0, diff = 0;
        std::vector<uint8_t> buf(4 * 64 + 16);
        for (const R& r : rs)
            for (size_t off : {size_t(0), size_t(1), size_t(3), size_t(6)})
                for (int64_t pos : {int64_t(-1), int64_t(0), int64_t(r.count / 2), int64_t(r.count) - 1}) {
                    for (uint64_t i = 0; i < r.count; ++i)
                        std::memcpy(buf.data() + off + r.width * i, int64_t(i) == pos ? &r.bad : &r.one, r.width);
                    int rc[2];
                    std::string why[2];
                    for (int sw = 0; sw < 2; ++sw) {
                        ConvertOptions o;
                        o.fast_finite_swar = sw == 1;
                        EmitCollector c(9, o);
                        rc[sw] = c.receive(r.kind, r.L, r.type, 0, buf.data() + off, r.count);
                        why[sw] = c.error();
                    }
                    ++cases;
                    const bool want_refuse = pos >= 0;
                    if (rc[0] != rc[1] || why[0] != why[1] || rc[1] != (want_refuse ? 1 : 0) || (want_refuse && !has(why[1], "nonfinite"))) ++diff;
                }
        check(diff == 0, "EmitCollector refusals: " + std::to_string(cases) +
                             " chunks (nonfinite first / middle / last / none, offsets 0 1 3 6, F32 / F16 / BF16): fast_finite_swar 1 == 0 (rc, reason)");
    }
    {   // information only (no pass / fail on the times): 1 GiB of finite F16, scalar vs SWAR, best of 3
        const size_t bytes = size_t(1) << 30;
        std::vector<uint8_t> big;
        try { big.resize(bytes); } catch (const std::exception&) { skip("SWAR timing: 1 GiB not available"); return; }
        for (size_t i = 0; i < bytes; i += 2) {
            const uint16_t h = uint16_t(((i * 2654435761u) >> 7) & 0x7BFFu);   // exponent <= 30: finite
            std::memcpy(big.data() + i, &h, 2);
        }
        double best[2] = {1e30, 1e30};
        bool res[2] = {false, false};
        for (int rep = 0; rep < 3; ++rep)
            for (int sw = 0; sw < 2; ++sw) {
                const auto t0 = std::chrono::steady_clock::now();
                res[sw] = sw ? all_finite_swar(kEmitF16, big.data(), bytes / 2) : all_finite_scalar(kEmitF16, big.data(), bytes / 2);
                best[sw] = std::min(best[sw], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        std::printf("info SWAR timing (1 GiB F16, all finite, best of 3): scalar %.1f ms (%.2f GB/s), swar %.1f ms (%.2f GB/s), %.2fx\n",
                    best[0], double(bytes) / best[0] / 1e6, best[1], double(bytes) / best[1] / 1e6, best[0] / best[1]);
        check(res[0] && res[1], "SWAR timing buffer: both report finite");
    }
}

int main(int argc, char** argv) {
    std::string vectors = "tests/fast_prefill/vectors", golden, tmp;
    std::vector<std::string> cases = {"x01_64k_back_lookup", "x02_48k_front_sum_rare", "x03_32k_front_twohop"};
    bool payload = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--vectors" && more) vectors = argv[++i];
        else if (a == "--golden" && more) golden = argv[++i];
        else if (a == "--tmp" && more) tmp = argv[++i];
        else if (a == "--cases" && more) cases = detail::split(argv[++i], ',');
        else if (a == "--skip-p0img-payload") payload = false;
        else {
            std::fprintf(stderr, "usage: %s [--vectors DIR] [--golden DIR] [--cases a,b] [--skip-p0img-payload] [--tmp DIR]\n", argv[0]);
            return 2;
        }
    }
    section_vectors(vectors, tmp);
    section_refusals();
    section_pool();                                   // W239 build 5 Part 3
    section_finite_swar();                            // W245 build 6a C1
    if (!golden.empty()) section_golden(golden, cases, payload);
    else skip("4. golden handoffs (no --golden)");
    std::printf("%s: %d failure(s), %d skipped\n", failures ? "FAILED" : "PASSED", failures, skips);
    return failures ? 1 : 0;
}
