// include/strata/glm/fast_prefill_convert.hpp: the fast-prefill DLL's emit
// stream -> PrefixImage v1 (include/strata/glm/prefix_image.hpp) for Engine::import_prefix.  Host only (no CUDA),
// header only, C++17.  Nothing is written to disk.
//
// Collector / converter rules: validates (kind, L), type, order / duplicate / range, empty or > 4 MiB chunk,
// null pointer, nonfinite values, and final completeness.  Conversion copies KDA state ([h][key][value]),
// swaps conv history (tap, q/k/v), copies latent / pooled rows [0,n) / [0,n/4), reads raw key / gate for
// the last min(8, n) absolute positions from ring row p % ring, widens hprev BF16 -> FP32, keeps logits FP32,
// drops residual, and writes canonical metadata keys.  Layers: KDA = 0..44 except 3, 7, .., 43; MLA trunk = 3, 7, .., 43; NextN = 45.
//
// The emit ABI: emit(user, kind, L, type, offset, data, count) with
// offset / count in elements, chunks of at most 4 MiB, 0 = accepted (anything else stops the export).  Kinds: 1 hidden
// (BF16 4096, L -1), 2 residual (BF16 4 x 4096, L -1, dropped), 3 KDA state (F32 64x128x128), 4 conv history (F32
// [tap 3][q,k,v 3][64][128]), 5 latent (F16 n x 512), 6 raw key / 7 raw gate (F16 ring x 128), 8 pool (F16 (n/4) x 128),
// 10 head logits (F32 154880, L -1).  Types: 0 F32, 1 BF16 bits, 3 F16 bits.  The DLL emits KDA (3, 4) per layer, MLA
// (5, 8, 6, 7) per layer, then 1, 2, 10; like the Collector, only each (kind, L)'s own order is enforced.
//
// kv_in_place (for a DLL v3 that writes latent / pool straight into the engine's KV buffers; not built, default OFF):
// kinds 5 / 8 are refused, no latent / pooled array is made, meta kv_in_place = 1 marks the image.  Such an image does
// not pass prefix_image_check_layout (latent / pooled absent); check_kv_in_place_layout checks it instead.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strata/glm/prefix_image.hpp"

namespace strata::glm::fastpf {

/// prefix_from_prefill/src/native.h PrefixEmit.
using PrefixEmitFn = int (*)(void* user, int kind, int L, int type, uint64_t offset, const void* data, uint64_t count);

inline constexpr int kEmitHidden = 1, kEmitResidual = 2, kEmitState = 3, kEmitHistory = 4, kEmitLatent = 5, kEmitRawKey = 6,
                     kEmitRawGate = 7, kEmitPool = 8, kEmitHead = 10;
inline constexpr int kEmitF32 = 0, kEmitBF16 = 1, kEmitF16 = 3;
inline constexpr uint64_t kEmitChunkBytes = uint64_t(4) << 20;  // export_method.inc chunk; Collector refuses more
inline constexpr int64_t kEmitMaxTokens = 262144;                // native_adapter.MAX_TOKENS (request.h kMaxTotal)
inline constexpr int kDllRawRing = 8;                            // export_method.inc: 8 x 128 raw rows per MLA layer
inline constexpr int kKdaHeads = 64, kKdaDim = 128, kKdaInner = 8192, kLatentDim = 512, kIndexDim = 128, kEmbd = 4096,
                     kHcStreams = 4, kVocab = 154880;
inline constexpr const char* kSourceSchema = "glmnext.poc2c2a.native-prefix.v1";   // convert_glmnext.SRC_SCHEMA
inline constexpr const char* kProducer = "glmnext-x8d-resident";
inline constexpr const char* kHprevSource = "glmnext BF16 final hidden widened exactly to FP32";

inline std::vector<int> mla_trunk_layers() {
    std::vector<int> v;
    for (int L = 3; L < 45; L += 4) v.push_back(L);
    return v;
}
inline std::vector<int> kda_trunk_layers() {
    std::vector<int> v;
    for (int L = 0; L < 45; ++L)
        if (L % 4 != 3) v.push_back(L);
    return v;
}
/// The geometry convert() produces (prefix_image.py KDA_LAYERS / MLA_TRUNK, NextN present).
inline PrefixLayout convert_prefix_layout() {
    PrefixLayout l;
    l.kda = kda_trunk_layers();
    l.mla = mla_trunk_layers();
    l.nextn = true;
    return l;
}
/// Host bytes of the image for n tokens (what EmitCollector allocates): 0.97 GB at 62,791, 3.58 GB at 262,144.
inline uint64_t image_host_bytes(int64_t n, bool kv_in_place) {
    const uint64_t r = uint64_t(std::min<int64_t>(kPrefixRawRows, n)), u = uint64_t(n);
    const uint64_t kda = 34 * (uint64_t(kKdaHeads) * kKdaDim * kKdaDim + uint64_t(9) * kKdaHeads * kKdaDim) * 4;
    const uint64_t mla = 12 * ((kv_in_place ? 0 : u * kLatentDim * 2 + (u / 4) * kIndexDim * 2) + 2 * r * kIndexDim * 2);
    return kda + mla + uint64_t(kEmbd) * 4 + uint64_t(kVocab) * 4;
}

struct ConvertOptions {
    int raw_ring = kDllRawRing;             // physical rows of kinds 6 / 7 (DLL: 8; handoff.repack / production: 8256)
    bool kv_in_place = false;               // DLL v3 (not built): KV written in place, kinds 5 / 8 refused
    bool check_layout = true;               // finish() runs prefix_image_check_layout (convert() runs pi.validate);
                                            // import_prefix checks the layout again, so a caller may turn this off
    std::string producer = kProducer;       // meta producer (convert()'s value)
    std::vector<std::pair<std::string, std::string>> extra_meta;   // convert(extra_meta=): replace in place or append
    // GLMNEXT-26 W239 build 5 Part 3 (STRATA_GLM_FAST_PREFILL_OPT bit 0; defaults = the 8fd12da5 behaviour):
    bool uninit_arrays = false;             // true: the image arrays are not zeroed (every byte is written before finish)
    PrefixBufferPool* buffer_pool = nullptr;   // non-null: the arrays come from / go back to this pool (engine thread)
    // GLMNEXT-26 W245 build 6a C1 (STRATA_GLM_FAST_FINITE_SWAR=1; default false = the scalar scan of eb9a8d13):
    bool fast_finite_swar = false;          // true: EmitCollector's finiteness check is all_finite_swar (same answers)
};

/// The native export's finiteness check (the eb9a8d13 EmitCollector::all_finite): false when an element's exponent is
/// all ones (Inf / NaN).  type kEmitF32: count 4-byte elements; kEmitF16: 0x7C00; any other type: BF16 (0x7F80).
inline bool all_finite_scalar(int type, const uint8_t* p, uint64_t count) noexcept {
    if (type == kEmitF32) {
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t u;
            std::memcpy(&u, p + 4 * i, 4);
            if ((u & 0x7F800000u) == 0x7F800000u) return false;
        }
        return true;
    }
    const uint32_t mask = type == kEmitF16 ? 0x7C00u : 0x7F80u;   // F16 / BF16 exponent all ones = Inf / NaN
    for (uint64_t i = 0; i < count; ++i) {
        uint16_t h;
        std::memcpy(&h, p + 2 * i, 2);
        if ((uint32_t(h) & mask) == mask) return false;
    }
    return true;
}

namespace finite_detail {
/// OR over `words` 8-byte words of ((w & M) + A) & S, 4 words a step, no branch on the data.  Per lane (width W, exponent
/// mask M1 = 2^(W-1) - A1, A1 = the exponent's lowest bit, S1 = 2^(W-1)): (x & M1) + A1 <= 2^(W-1) < 2^W, so no carry
/// leaves a lane, and the lane's top bit is set iff its exponent is all ones.  The sign bit is masked off by M.
inline uint64_t swar_bad(const uint8_t* q, uint64_t words, uint64_t M, uint64_t A, uint64_t S) noexcept {
    uint64_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, i = 0;
    for (; i + 4 <= words; i += 4) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, q + 8 * (i + 0), 8);
        std::memcpy(&w1, q + 8 * (i + 1), 8);
        std::memcpy(&w2, q + 8 * (i + 2), 8);
        std::memcpy(&w3, q + 8 * (i + 3), 8);
        b0 |= ((w0 & M) + A) & S;
        b1 |= ((w1 & M) + A) & S;
        b2 |= ((w2 & M) + A) & S;
        b3 |= ((w3 & M) + A) & S;
    }
    for (; i < words; ++i) {
        uint64_t w;
        std::memcpy(&w, q + 8 * i, 8);
        b0 |= ((w & M) + A) & S;
    }
    return b0 | b1 | b2 | b3;
}
}  // namespace finite_detail

/// GLMNEXT-26 W245 build 6a C1: all_finite_scalar's answer for every input (W244 S2: tested against it over all 65,536
/// F16 / BF16 patterns), as a branchless 64-bit SWAR scan.  Pure C++17 (std::memcpy only: no alignment or aliasing UB,
/// no AVX2); reads exactly [p, p + count * width).
inline bool all_finite_swar(int type, const uint8_t* p, uint64_t count) noexcept {
    if (type == kEmitF32) {
        const uint64_t words = count >> 1;                                   // 2 F32 a word
        uint64_t bad = finite_detail::swar_bad(p, words, 0x7F8000007F800000ull, 0x0080000000800000ull, 0x8000000080000000ull);
        if (count & 1u) {                                                    // the 4-byte tail
            uint32_t u;
            std::memcpy(&u, p + 8 * words, 4);
            bad |= uint64_t(((u & 0x7F800000u) + 0x00800000u) & 0x80000000u);
        }
        return bad == 0;
    }
    const bool f16 = type == kEmitF16;
    const uint64_t M = f16 ? 0x7C007C007C007C00ull : 0x7F807F807F807F80ull;
    const uint64_t A = f16 ? 0x0400040004000400ull : 0x0080008000800080ull;
    const uint64_t words = count >> 2;                                       // 4 F16 / BF16 a word
    uint64_t bad = finite_detail::swar_bad(p, words, M, A, 0x8000800080008000ull);
    const uint32_t m1 = uint32_t(M & 0xFFFFu), a1 = uint32_t(A & 0xFFFFu);
    for (uint64_t i = words << 2; i < count; ++i) {                          // the 1..3 element tail
        uint16_t h;
        std::memcpy(&h, p + 2 * i, 2);
        bad |= uint64_t(((uint32_t(h) & m1) + a1) & 0x8000u);
    }
    return bad == 0;
}

/// prefix_image_check_layout for a kv_in_place image: the same meta, NextN, capacity, dtype / shape and finiteness
/// rules without mla/<L>/latent and mla/<L>/pooled, and meta kv_in_place must be 1.  Returns n, or -1 with err.
inline int64_t check_kv_in_place_layout(const PrefixImage& img, const PrefixLayout& lay, int64_t capacity, bool* ignored_nextn,
                                        std::string& err, bool check_finite = true) {
    using namespace prefix_detail;
    if (ignored_nextn) *ignored_nextn = false;
    // the exclusive format first (a native KV tag, a duplicated / invalid kv_in_place is refused here too)
    PrefixImageFormatInfo fmt;
    if (!prefix_image_classify(img, fmt, err)) return -1;
    if (fmt.format != PrefixImageFormat::KvInPlace) { err = "prefix image: meta kv_in_place is not 1"; return -1; }
    uint64_t n = 0, mpos = 0, rr = 0, rb = 0;
    const std::string nx = img.get("nextn");
    if (!parse_u64(img.get("position"), n) || n < 1 || !parse_u64(img.get("mpos"), mpos) || !parse_u64(img.get("raw_rows"), rr) ||
        !parse_u64(img.get("raw_begin"), rb) || (nx != "0" && nx != "1") || img.get("layout") != "prod-v1" ||
        !is_hex64(img.get("tokens_sha256"))) {
        err = "prefix image: meta";
        return -1;
    }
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
        want[p + "raw_key"] = {"f16", {int64_t(R), lay.idx}};
        want[p + "raw_gate"] = {"f16", {int64_t(R), lay.idx}};
    }
    if (has_nextn) want["hprev"] = {"f32", {lay.embd}};
    if (img.find("logits")) want["logits"] = {"f32", {lay.vocab}};
    if (want.size() != img.arrays.size()) { err = "prefix image: array set size differs from the kv_in_place layout"; return -1; }
    std::set<std::string> seen;
    for (const auto& a : img.arrays) {
        if (!seen.insert(a.name).second) { err = "prefix image: duplicate array " + a.name; return -1; }
        const auto it = want.find(a.name);
        if (it == want.end()) { err = "prefix image: unexpected array " + a.name; return -1; }
        if (a.dtype != it->second.first || a.shape != it->second.second) { err = "prefix image: dtype/shape of " + a.name; return -1; }
        const size_t count = a.elements();
        // the byte count before any element is read (always, also with check_finite = false)
        if (a.data.size() != count * a.item()) { err = "prefix image: bytes of " + a.name; return -1; }
        if (check_finite) {
            for (size_t i = 0; i < count; ++i) {
                bool finite;
                if (a.dtype == "f32") { float v; std::memcpy(&v, a.data.data() + 4 * i, 4); finite = std::isfinite(v); }
                else { uint16_t h; std::memcpy(&h, a.data.data() + 2 * i, 2); finite = (h & 0x7C00) != 0x7C00; }
                if (!finite) { err = "prefix image: nonfinite value in " + a.name; return -1; }
            }
        }
    }
    return int64_t(n);
}

/// native_adapter.Collector + convert_glmnext.convert() for one export of `position` tokens.  Hand `&EmitCollector::emit`
/// and `this` to the DLL (p2_prefix_run_borrowed_v1's emit / user); the DLL calls it on its own thread, one call at a
/// time.  The image arrays are allocated here (image_host_bytes); finish() fills the raw tail and the meta and moves the
/// image out.  The constructor throws std::invalid_argument for a bad position / ring (Collector: 'native token count').
class EmitCollector {
public:
    explicit EmitCollector(int64_t position, ConvertOptions opt = ConvertOptions{}) : n_(position), opt_(std::move(opt)) {
        if (n_ < 1 || n_ > kEmitMaxTokens) throw std::invalid_argument("native token count");
        if (opt_.raw_ring < 8 || opt_.raw_ring % 4) throw std::invalid_argument("raw ring must be aligned and hold at least eight rows");
        rows_ = std::min<int64_t>(kPrefixRawRows, n_);
        const std::vector<int> kda = kda_trunk_layers();
        std::vector<int> mla = mla_trunk_layers();
        mla.push_back(kPrefixNextN);
        img_.arrays.reserve(kda.size() * 2 + mla.size() * 4 + 2);
        for (int L : kda) {
            const std::string p = "kda/" + std::to_string(L) + "/";
            add(kEmitState, L, kEmitF32, uint64_t(kKdaHeads) * kKdaDim * kKdaDim, put(p + "state", "f32", {kKdaHeads, kKdaDim, kKdaDim}), -1);
            add(kEmitHistory, L, kEmitF32, uint64_t(9) * kKdaHeads * kKdaDim, put(p + "hist", "f32", {3, 3, kKdaInner}), -1);
        }
        for (int L : mla) {
            const std::string p = "mla/" + std::to_string(L) + "/";
            if (!opt_.kv_in_place) {
                add(kEmitLatent, L, kEmitF16, uint64_t(n_) * kLatentDim, put(p + "latent", "f16", {n_, kLatentDim}), -1);
                add(kEmitPool, L, kEmitF16, uint64_t(n_ / 4) * kIndexDim, put(p + "pooled", "f16", {n_ / 4, kIndexDim}), -1);
            }
            RawTail t;
            t.key_array = put(p + "raw_key", "f16", {rows_, kIndexDim});
            t.gate_array = put(p + "raw_gate", "f16", {rows_, kIndexDim});
            t.key_ring = int(rings_.size());
            rings_.emplace_back(size_t(opt_.raw_ring) * kIndexDim, uint16_t(0));
            t.gate_ring = int(rings_.size());
            rings_.emplace_back(size_t(opt_.raw_ring) * kIndexDim, uint16_t(0));
            add(kEmitRawKey, L, kEmitF16, uint64_t(opt_.raw_ring) * kIndexDim, -1, t.key_ring);
            add(kEmitRawGate, L, kEmitF16, uint64_t(opt_.raw_ring) * kIndexDim, -1, t.gate_ring);
            raws_.push_back(t);
        }
        add(kEmitHidden, -1, kEmitBF16, uint64_t(kEmbd), put("hprev", "f32", {kEmbd}), -1);
        add(kEmitResidual, -1, kEmitBF16, uint64_t(kHcStreams) * kEmbd, -1, -1);
        add(kEmitHead, -1, kEmitF32, uint64_t(kVocab), put("logits", "f32", {kVocab}), -1);
    }
    EmitCollector(const EmitCollector&) = delete;
    EmitCollector& operator=(const EmitCollector&) = delete;
    /// W239 Part 3: an image never handed out (refused, incomplete, cancelled) gives its buffers back to the pool, sizes 0.
    ~EmitCollector() {
        if (opt_.buffer_pool && !finished_) opt_.buffer_pool->recycle(img_);
    }

    /// The PrefixEmit callback: user = the EmitCollector.
    static int emit(void* user, int kind, int L, int type, uint64_t offset, const void* data, uint64_t count) {
        return user ? static_cast<EmitCollector*>(user)->receive(kind, L, type, offset, data, count) : 1;
    }

    /// One chunk.  0 = accepted; 1 = refused (error() says why; the first refusal stands and refuses everything after it).
    int receive(int kind, int L, int type, uint64_t offset, const void* data, uint64_t count) noexcept {
        try {
            if (finished_) return refuse("native export after finish()");
            if (!error_.empty()) return 1;
            if (opt_.kv_in_place && (kind == kEmitLatent || kind == kEmitPool))
                return refuse("kv_in_place: kind " + std::to_string(kind) + " (latent / pool, L " + std::to_string(L) +
                              ") must not be emitted, the DLL writes the KV in place");
            const int t = kind >= 0 && kind <= 10 && L >= -1 && L <= 45 ? slot_[size_t(kind) * 47 + size_t(L + 1)] : -1;
            if (t < 0) return refuse("native export: unknown (kind " + std::to_string(kind) + ", L " + std::to_string(L) + ")");
            Target& g = targets_[size_t(t)];
            if (type != g.type || offset != g.seen || count < 1 || count > g.total - g.seen)
                return refuse("native export type/order/bounds: kind " + std::to_string(kind) + " L " + std::to_string(L) + " type " +
                              std::to_string(type) + " offset " + std::to_string(offset) + " count " + std::to_string(count) +
                              " (want type " + std::to_string(g.type) + ", offset " + std::to_string(g.seen) + ", total " +
                              std::to_string(g.total) + ")");
            const uint64_t width = type == kEmitF32 ? 4 : 2;
            if (count * width > kEmitChunkBytes || !data)
                return refuse("native export chunk/null: kind " + std::to_string(kind) + " L " + std::to_string(L) + " count " + std::to_string(count));
            const uint8_t* p = static_cast<const uint8_t*>(data);
            if (!all_finite(type, p, count)) return refuse("nonfinite native export: kind " + std::to_string(kind) + " L " + std::to_string(L));
            store(g, offset, p, count);
            g.seen += count;
            received_bytes_ += count * width;
            return 0;
        } catch (...) {   // never let an exception cross the DLL's frames
            if (error_.empty()) error_ = "native export: the receiver failed";
            return 1;
        }
    }

    /// tokens_sha256 of the prompt (int32 LE).  The count must be the position (convert_glmnext main: ids count != position).
    bool set_tokens(const int32_t* ids, size_t n, std::string& err) {
        if (!ids || int64_t(n) != n_) {
            err = "fast prefill convert: " + std::to_string(n) + " token ids for position " + std::to_string(n_) + " (pos mismatch)";
            return false;
        }
        tokens_sha256_ = prefix_tokens_sha256(ids, n);
        return true;
    }
    bool set_tokens_sha256(const std::string& hex, std::string& err) {
        if (!prefix_detail::is_hex64(hex)) { err = "fast prefill convert: tokens_sha256 is not 64 lowercase hex digits"; return false; }
        tokens_sha256_ = hex;
        return true;
    }

    /// The first target that is not complete ("" when every (kind, L) holds all its elements).
    std::string missing() const {
        uint64_t any = 0;
        bool nextn = false;
        for (const auto& g : targets_) {
            any += g.seen;
            if (g.layer == kPrefixNextN && g.seen) nextn = true;
        }
        if (!any) return "nothing was emitted";
        if (!nextn) return "the NextN (L45) state is missing";
        for (const auto& g : targets_)
            if (g.seen != g.total)
                return "kind " + std::to_string(g.kind) + " L " + std::to_string(g.layer) + " has " + std::to_string(g.seen) + " of " +
                       std::to_string(g.total) + " elements";
        return std::string();
    }
    bool complete() const { return missing().empty(); }

    /// Collector.finish + convert(): everything received, tokens set -> the image (raw tail, meta, layout check).
    /// On success the collector is spent (receive / finish refuse afterwards).
    bool finish(PrefixImage& out, std::string& err) {
        if (finished_) { err = "fast prefill convert: finish() after finish()"; return false; }
        if (!error_.empty()) { err = "incomplete native prefix export: " + error_; return false; }
        const std::string gap = missing();
        if (!gap.empty()) { err = "incomplete native prefix export: " + gap; return false; }
        if (tokens_sha256_.empty()) { err = "fast prefill convert: tokens_sha256 is not set (set_tokens)"; return false; }
        // convert_glmnext.py:109-110, 121-122: rows of the absolute positions n-R .. n-1, physical row p % ring
        const size_t row_bytes = size_t(kIndexDim) * 2;
        for (const auto& t : raws_) {
            for (int64_t i = 0; i < rows_; ++i) {
                const size_t src = size_t((n_ - rows_ + i) % opt_.raw_ring) * kIndexDim;
                std::memcpy(img_.arrays[size_t(t.key_array)].data.data() + size_t(i) * row_bytes, rings_[size_t(t.key_ring)].data() + src, row_bytes);
                std::memcpy(img_.arrays[size_t(t.gate_array)].data.data() + size_t(i) * row_bytes, rings_[size_t(t.gate_ring)].data() + src, row_bytes);
            }
        }
        // convert_glmnext.py:132-137 (keys and order; no handoff -> source_state_sha256 ''), extra_meta, then kv_in_place
        const std::string pos = std::to_string(n_), raw_rows = std::to_string(rows_), raw_begin = std::to_string(n_ - rows_);
        img_.meta = {{"position", pos}, {"mpos", pos}, {"nextn", "1"}, {"raw_rows", raw_rows}, {"raw_begin", raw_begin},
                     {"tokens_sha256", tokens_sha256_}, {"producer", opt_.producer}, {"layout", "prod-v1"},
                     {"source_schema", kSourceSchema}, {"source_state_sha256", ""}, {"residual", "dropped"},
                     {"hprev_source", kHprevSource}};
        for (const auto& kv : opt_.extra_meta) img_.set(kv.first, kv.second);
        if (opt_.kv_in_place) img_.set("kv_in_place", "1");
        for (const auto& kv : img_.meta)
            if (!prefix_detail::key_ok(kv.first, false) || !prefix_detail::value_ok(kv.second)) {
                err = "fast prefill convert: bad meta " + kv.first;
                return false;
            }
        if (opt_.check_layout) {
            bool ignored = false;
            const int64_t got = opt_.kv_in_place ? check_kv_in_place_layout(img_, convert_prefix_layout(), n_, &ignored, err)
                                                 : prefix_image_check_layout(img_, convert_prefix_layout(), n_, &ignored, err);
            if (got != n_) {
                if (err.empty()) err = "fast prefill convert: layout check";
                return false;
            }
        }
        out = std::move(img_);
        img_ = PrefixImage{};
        rings_.clear();
        finished_ = true;
        err.clear();
        return true;
    }

    const std::string& error() const { return error_; }
    int64_t position() const { return n_; }
    const ConvertOptions& options() const { return opt_; }
    uint64_t received_bytes() const { return received_bytes_; }

private:
    struct Target {
        int kind = 0, layer = 0, type = 0;
        uint64_t total = 0, seen = 0;
        int array = -1, ring = -1;
    };
    struct RawTail {
        int key_array = -1, gate_array = -1, key_ring = -1, gate_ring = -1;
    };
    int64_t n_ = 0;
    int64_t rows_ = 0;                                      // R = min(8, n)
    ConvertOptions opt_;
    PrefixImage img_;
    std::vector<Target> targets_;
    std::vector<int> slot_ = std::vector<int>(size_t(11) * 47, -1);   // (kind 0..10, L -1..45) -> target
    std::vector<std::vector<uint16_t>> rings_;
    std::vector<RawTail> raws_;
    std::string tokens_sha256_, error_;
    uint64_t received_bytes_ = 0;
    bool finished_ = false;

    int put(const std::string& name, const char* dtype, std::vector<int64_t> shape) {
        if (opt_.buffer_pool) {                           // W239 Part 3: a kept buffer (its capacity), zeroed unless uninit
            PrefixArray a;
            a.name = name;
            a.dtype = dtype;
            if (a.item() == 0) throw std::invalid_argument("fast prefill convert: unknown dtype " + a.dtype + " of " + name);
            a.shape = std::move(shape);
            a.data = opt_.buffer_pool->take(name, a.elements() * a.item(), !opt_.uninit_arrays);
            img_.arrays.push_back(std::move(a));
        } else {
            img_.put(name, dtype, std::move(shape), !opt_.uninit_arrays);
        }
        return int(img_.arrays.size()) - 1;
    }
    void add(int kind, int L, int type, uint64_t total, int array, int ring) {
        Target t;
        t.kind = kind;
        t.layer = L;
        t.type = type;
        t.total = total;
        t.array = array;
        t.ring = ring;
        slot_[size_t(kind) * 47 + size_t(L + 1)] = int(targets_.size());
        targets_.push_back(t);
    }
    int refuse(const std::string& why) {
        if (error_.empty()) error_ = why;
        return 1;
    }
    bool all_finite(int type, const uint8_t* p, uint64_t count) const noexcept {   // W245 C1: SWAR only when asked
        return opt_.fast_finite_swar ? all_finite_swar(type, p, count) : all_finite_scalar(type, p, count);
    }
    void store(const Target& g, uint64_t offset, const uint8_t* p, uint64_t count) {
        switch (g.kind) {
        case kEmitState:
        case kEmitLatent:
        case kEmitPool:
        case kEmitHead: {
            const uint64_t width = g.type == kEmitF32 ? 4 : 2;
            std::memcpy(img_.arrays[size_t(g.array)].data.data() + offset * width, p, size_t(count * width));
            break;
        }
        case kEmitHistory: {   // glmnext [tap][q,k,v][h*128+d] -> production [q,k,v][tap][h*128+d] (convert_glmnext.py:108)
            uint8_t* dst = img_.arrays[size_t(g.array)].data.data();
            uint64_t i = 0;
            while (i < count) {
                const uint64_t j = offset + i, block = j / kKdaInner, within = j % kKdaInner;
                const uint64_t take = std::min<uint64_t>(count - i, uint64_t(kKdaInner) - within);
                const uint64_t tap = block / 3, qkv = block % 3;
                std::memcpy(dst + ((qkv * 3 + tap) * kKdaInner + within) * 4, p + i * 4, size_t(take * 4));
                i += take;
            }
            break;
        }
        case kEmitRawKey:
        case kEmitRawGate:
            std::memcpy(rings_[size_t(g.ring)].data() + offset, p, size_t(count * 2));
            break;
        case kEmitHidden: {    // BF16 -> FP32 exactly: the 16 bits move to the top (native_adapter.py:66-67)
            uint8_t* dst = img_.arrays[size_t(g.array)].data.data();
            for (uint64_t i = 0; i < count; ++i) {
                uint16_t h;
                std::memcpy(&h, p + 2 * i, 2);
                const uint32_t u = uint32_t(h) << 16;
                std::memcpy(dst + (offset + i) * 4, &u, 4);
            }
            break;
        }
        default:               // kEmitResidual: checked and counted, then dropped (the production decode keeps none)
            break;
        }
    }
};

}  // namespace strata::glm::fastpf
