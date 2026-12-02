// include/strata/glm/fast_prefill_plan.hpp: the program planner for the fast-prefill
// DLL (prefix_native.dll) = the resident device layout, the pass split and the PI_PREFILL_MODEL_V2 model.tsv.
// Host only (no CUDA), header only, C++17.
//
// Computes device layout, resident pass splits, and model.tsv metadata.  With the default
// LayoutOptions (= DLL v1: two IQ faces, 24 x 32 MiB LtPlan workspaces, scratch / weights / raw
// 896 / 384 / 128 MiB), src/glm/fast_prefill_plan_test.cpp checks the regions, passes, and model.tsv bytes.
//
// layout_options_v2() = the DLL v2 program of w172 PLAN2.md section 2 (D + L, with A): faces 1 (no iq1 R row: the v2
// DLL then runs one IQ face, the C4 contract), plan_bytes 32 MiB (one LtPlan workspace shared by every plan; the A row
// carries it), scratch / weights / raw 704 / 320 / 80 MiB (W136 A1s, the larger margins).  The DLL v1 refuses both
// (check_borrow wants 24 x 32 MiB, Resident wants region iq1): write v2 programs only for a v2 DLL.
//
// Files: reads only the pack's glm_model.json, glm_tensors.tsv and glm_experts.tsv (the last only for its sha256, as
// program.py does).  Never opens a GGUF shard: a T row copies its shard's path from glm_model.json.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "strata/glm/prefix_image.hpp"   // prefix_sha256 (the pack header digests of program.json)

namespace strata::glm::fastpf {

inline constexpr uint64_t kMiB = uint64_t(1) << 20;
inline constexpr uint64_t kGiB = uint64_t(1) << 30;
inline constexpr uint64_t kAlign = 256;                        // layout.py align()
inline constexpr uint64_t kWorkspaceBytes = 32 * kMiB;         // p3b::LtPlan workspace (borrow.h kWorkspaceBytes)
inline constexpr int kWorkspaces = 24;                         // layout.py external_plan_bytes = 24 x 32 MiB
inline constexpr int64_t kMaxPassTokens = 65536;               // layout.py / request.h kMaxPass
inline constexpr int64_t kMaxTotalTokens = 262144;             // request.h kMaxTotal (the 256K profile)
inline constexpr int kMainLayers = 45;                         // program.py: full main trunk 0..44
inline constexpr int kNextNLayer = 45;                         // its T rows ride along (program.py `selected+[45]`)
inline constexpr const char* kModelTsvMagic = "PI_PREFILL_MODEL_V2";

inline uint64_t align_up(uint64_t n, uint64_t a = kAlign) { return (n + a - 1) / a * a; }

/// The knobs of the program.  Default = layout.py's constants (DLL v1).
struct LayoutOptions {
    int faces = 2;                                              // 2: iq0 + iq1 (DLL v1); 1: iq0 only (DLL v2)
    uint64_t plan_bytes = uint64_t(kWorkspaces) * kWorkspaceBytes;   // A row field 2: 24 x 32 MiB or 32 MiB (v2)
    uint64_t scratch = 896 * kMiB;
    uint64_t weights = 384 * kMiB;
    uint64_t raw = 128 * kMiB;
    int row_window = 16384;
    int tile = 1024;
    int iq_chunk = 0;                                           // 0: full 288-expert iq0; 16 or 8: chunk-streamed iq0 (Phase 2A/2B)
    int iq_nbuf = 0;                                            // 0 when iq_chunk == 0; 2 when iq_chunk > 0
    int moe_chunk = 16;                                         // expanded moe_weights experts per buffer (16 or 8)
    bool kv_in_place = false;                                   // R7.4 Phase 2C: kv region holds only 4096 B/layer raw_key/raw_gate
};
inline LayoutOptions layout_options_v1() { return LayoutOptions{}; }
inline LayoutOptions layout_options_v2() {
    LayoutOptions o;
    o.faces = 1;
    o.plan_bytes = kWorkspaceBytes;
    o.scratch = 704 * kMiB;
    o.weights = 320 * kMiB;
    o.raw = 80 * kMiB;
    return o;
}
/// Phase 1 (Tier 1a): low-memory full-IQ fallback (works on old DLLs without chunk_iq): -444 MB vs v2 default.
inline LayoutOptions layout_options_lowmem_v2_mid() {
    LayoutOptions o = layout_options_v2();
    o.scratch = 320 * kMiB;
    o.weights = 288 * kMiB;
    o.raw = 72 * kMiB;
    o.row_window = 8192;
    o.tile = 512;
    return o;
}
/// Phase 1 (Tier 1b): minimum full-IQ fallback (works on old DLLs without chunk_iq): -579 MB vs v2 default.
inline LayoutOptions layout_options_lowmem_v2_min() {
    LayoutOptions o = layout_options_lowmem_v2_mid();
    o.scratch = 192 * kMiB;
    o.row_window = 4096;
    o.tile = 256;
    return o;
}
/// Phase 2A (Tier 2a): chunk-streamed IQ C=16, nbuf=2 (requires DLL p2_prefix_has_chunk_iq() == 1).
inline LayoutOptions layout_options_chunk_iq_c16() {
    LayoutOptions o = layout_options_lowmem_v2_mid();
    o.iq_chunk = 16;
    o.iq_nbuf = 2;
    o.moe_chunk = 16;
    return o;
}
/// Phase 2B (Tier 2b): chunk-streamed IQ C=8, nbuf=2, moe_C=8 (requires DLL p2_prefix_has_chunk_iq() == 1).
inline LayoutOptions layout_options_chunk_iq_c8() {
    LayoutOptions o = layout_options_lowmem_v2_min();
    o.iq_chunk = 8;
    o.iq_nbuf = 2;
    o.moe_chunk = 8;
    return o;
}

/// Diagnostic override SEIDAN_FASTPF_FORCE_CHUNK_IQ: unset / "" / "0" -> 0 (auto), "16" -> 16, "8" -> 8, else -1 (invalid).
inline int parse_force_chunk_iq(const char* v) noexcept {
    if (!v || !*v) return 0;
    const std::string s(v);
    if (s == "0") return 0;
    if (s == "16") return 16;
    if (s == "8") return 8;
    return -1;
}
inline int env_force_chunk_iq() noexcept {
    const char* v = std::getenv("SEIDAN_FASTPF_FORCE_CHUNK_IQ");
    if (!v || !*v) v = std::getenv("STRATA_GLM_FASTPF_FORCE_CHUNK_IQ");
    return parse_force_chunk_iq(v);
}

/// Opus 5.5 P1-2: diagnostic override SEIDAN_FASTPF_FORCE_TIER accepting v2_default, lowmem_v2_mid, lowmem_v2_min,
/// chunk_iq_c16, chunk_iq_c8 (default unset / "" / "auto" -> Auto). Allows exact same-tile parity verification on GPU.
enum class ForceTier : int { Unset = -2, Invalid = -1, Auto = 0, V2Default = 1, LowmemV2Mid = 2, LowmemV2Min = 3, ChunkIqC16 = 4, ChunkIqC8 = 5 };
inline ForceTier parse_force_tier(const char* v) noexcept {
    if (!v || !*v) return ForceTier::Auto;
    const std::string s(v);
    if (s == "auto") return ForceTier::Auto;
    if (s == "v2_default") return ForceTier::V2Default;
    if (s == "lowmem_v2_mid") return ForceTier::LowmemV2Mid;
    if (s == "lowmem_v2_min") return ForceTier::LowmemV2Min;
    if (s == "chunk_iq_c16") return ForceTier::ChunkIqC16;
    if (s == "chunk_iq_c8") return ForceTier::ChunkIqC8;
    return ForceTier::Invalid;
}
inline ForceTier env_force_tier() noexcept {
    const char* v = std::getenv("SEIDAN_FASTPF_FORCE_TIER");
    if (!v || !*v) v = std::getenv("STRATA_GLM_FASTPF_FORCE_TIER");
    return parse_force_tier(v);
}

/// R7.4 Phase 2C: SEIDAN_FASTPF_KV_IN_PLACE (strictly opt-in, default OFF; "1" enables direct KV write into Engine VRAM).
inline bool parse_kv_in_place_env(const char* v) noexcept {
    return v && std::string(v) == "1";
}
inline bool env_kv_in_place_enabled() noexcept {
    const char* v = std::getenv("SEIDAN_FASTPF_KV_IN_PLACE");
    if (!v || !*v) v = std::getenv("STRATA_GLM_FASTPF_KV_IN_PLACE");
    return parse_kv_in_place_env(v);
}

/// Quantized kv_in_place kill switch (SEIDAN_FASTPF_KV_IN_PLACE_QUANT / STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT).
/// Default (unset / empty): fp16 only (Q8/Q4 require explicit opt-in via "q8" or "all" plus matching DLL caps).
/// Exact match only: "fp16" -> Fp16Only, "q8" -> Fp16AndQ8, "all" -> All; any other non-empty value -> Invalid
/// (fail-closed to fp16 only; Engine::open logs one warning line to stderr).
enum class KvInPlaceQuantPolicy : int {
    Fp16Only = 0,
    Fp16AndQ8 = 1,
    All = 2,
    Invalid = -1,
};

inline KvInPlaceQuantPolicy parse_kv_in_place_quant_env(const char* v) noexcept {
    if (!v || !*v) return KvInPlaceQuantPolicy::Fp16Only;
    if (std::strcmp(v, "fp16") == 0) return KvInPlaceQuantPolicy::Fp16Only;
    if (std::strcmp(v, "q8") == 0) return KvInPlaceQuantPolicy::Fp16AndQ8;
    if (std::strcmp(v, "all") == 0) return KvInPlaceQuantPolicy::All;
    return KvInPlaceQuantPolicy::Invalid;
}

inline bool kv_in_place_quant_policy_allows(KvInPlaceQuantPolicy policy, int kvq_mode) noexcept {
    if (kvq_mode == 0) return true;
    if (kvq_mode == 1) return policy == KvInPlaceQuantPolicy::Fp16AndQ8 || policy == KvInPlaceQuantPolicy::All;
    if (kvq_mode == 2) return policy == KvInPlaceQuantPolicy::All;
    return false;
}

inline const char* env_kv_in_place_quant_raw(const char** out_name = nullptr) noexcept {
    const char* v = std::getenv("SEIDAN_FASTPF_KV_IN_PLACE_QUANT");
    if (v && *v) {
        if (out_name) *out_name = "SEIDAN_FASTPF_KV_IN_PLACE_QUANT";
        return v;
    }
    v = std::getenv("STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT");
    if (v && *v) {
        if (out_name) *out_name = "STRATA_GLM_FASTPF_KV_IN_PLACE_QUANT";
        return v;
    }
    if (out_name) *out_name = "SEIDAN_FASTPF_KV_IN_PLACE_QUANT";
    return nullptr;
}

/// Sanitize a raw environment value into a single-line bounded printable string for stderr warnings.
inline std::string sanitize_kv_in_place_quant_env_for_log(const char* v, size_t max_len = 64) {
    std::string out;
    if (!v) return out;
    for (size_t i = 0; v[i] != '\0'; ++i) {
        if (out.size() >= max_len) {
            out += "...";
            break;
        }
        const unsigned char c = static_cast<unsigned char>(v[i]);
        out.push_back((c >= 0x20u && c <= 0x7Eu) ? static_cast<char>(c) : '_');
    }
    return out;
}

inline KvInPlaceQuantPolicy env_kv_in_place_quant_policy() noexcept {
    return parse_kv_in_place_quant_env(env_kv_in_place_quant_raw());
}

// Test / diagnostic helper only: Engine::open reads and caches the policy once at open.
inline bool env_kv_in_place_quant_allowed(int kvq_mode) noexcept {
    return kv_in_place_quant_policy_allows(env_kv_in_place_quant_policy(), kvq_mode);
}

/// One main layer as program.py metadata() describes it (attention 'kda' or 'mla-dsa', dense FFN).
struct Layer {
    int index = 0;
    bool kda = false;
    bool dense = false;
};

/// GLM-5.3-Flash without a pack (tests, callers that only size a lend): MLA at 3, 7, .., 43, dense 0..2.
inline std::vector<Layer> standard_layers() {
    std::vector<Layer> v;
    for (int L = 0; L < kMainLayers; ++L) v.push_back(Layer{L, L % 4 != 3, L < 3});
    return v;
}
inline std::vector<int> all_main_layers() {
    std::vector<int> v;
    for (int L = 0; L < kMainLayers; ++L) v.push_back(L);
    return v;
}

struct Region {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

/// layout.py device_layout()'s dict.  reserved_peak_bytes = arena_bytes + external_plan_bytes = the span to lend.
struct DeviceLayout {
    int64_t tokens = 0;
    int64_t context = 0;
    std::vector<Region> regions;                                // layout.py order (iq1 absent when faces == 1)
    uint64_t arena_bytes = 0;
    uint64_t external_plan_bytes = 0;
    uint64_t reserved_peak_bytes = 0;
    int tile = 0;
    int row_window = 0;
    int iq_chunk = 0;                                           // 0: full iq0; 16 or 8: chunk-streamed iq0
    int iq_nbuf = 0;                                            // 0 when iq_chunk == 0; 2 when iq_chunk > 0
    int moe_chunk = 16;                                         // 16 or 8
    bool kv_in_place = false;                                   // R7.4 Phase 2C: true when latent/pooled live in engine KV
    const Region* find(const std::string& name) const {
        for (const auto& r : regions)
            if (r.name == name) return &r;
        return nullptr;
    }
};

inline void check_layout_options(const LayoutOptions& o) {
    if (o.faces != 1 && o.faces != 2) throw std::invalid_argument("fast prefill layout: faces must be 2 (DLL v1) or 1 (DLL v2)");
    if (o.plan_bytes != uint64_t(kWorkspaces) * kWorkspaceBytes && o.plan_bytes != kWorkspaceBytes)
        throw std::invalid_argument("fast prefill layout: plan_bytes must be 24 x 32 MiB (DLL v1) or 32 MiB (DLL v2 shared LtPlan workspace)");
    if (!o.scratch || !o.weights || !o.raw || o.scratch > 64 * kGiB || o.weights > 64 * kGiB || o.raw > 64 * kGiB)
        throw std::invalid_argument("fast prefill layout: scratch / weights / raw sizes");
    if (o.row_window < 1 || o.row_window > 32768 || o.tile < 1 || o.tile > 1024) throw std::invalid_argument("invalid tile/row window");
    if (o.iq_chunk == 0) {
        if (o.iq_nbuf != 0 || o.moe_chunk != 16)
            throw std::invalid_argument("fast prefill layout: full-IQ requires iq_nbuf == 0 and moe_chunk == 16");
    } else if (o.iq_chunk == 16 || o.iq_chunk == 8) {
        if (o.faces != 1 || o.plan_bytes != kWorkspaceBytes || o.iq_nbuf != 2 || o.moe_chunk != o.iq_chunk)
            throw std::invalid_argument("fast prefill layout: chunk-IQ requires v2 (faces 1, 32 MiB plan), iq_nbuf 2, moe_chunk == iq_chunk");
    } else {
        throw std::invalid_argument("fast prefill layout: iq_chunk must be 0, 16, or 8");
    }
    if (o.kv_in_place && (o.faces != 1 || o.plan_bytes != kWorkspaceBytes))
        throw std::invalid_argument("fast prefill layout: kv_in_place requires v2/v3 layout (faces 1, 32 MiB plan)");
}

/// layout.py:16-38 device_layout(tokens, context, iq_bytes, layers).  Throws std::invalid_argument like its ValueError.
inline DeviceLayout device_layout(int64_t tokens, int64_t context, uint64_t iq_bytes, const std::vector<Layer>& layers,
                                  const LayoutOptions& opt = LayoutOptions{}) {
    if (tokens < 1 || tokens > kMaxPassTokens || context < tokens || context % 4 || iq_bytes < 1 || context > (int64_t(1) << 31))
        throw std::invalid_argument("invalid resident context/pass/IQ capacity");
    check_layout_options(opt);
    uint64_t kda = 0, mla = 1;                                  // + 1: the NextN append (layout.py:21)
    for (const auto& l : layers) {
        if (l.kda) ++kda;
        else ++mla;
    }
    const uint64_t t = uint64_t(tokens), c = uint64_t(context);
    uint64_t iq0_bytes = iq_bytes;
    if (opt.iq_chunk > 0) {
        const uint64_t per_expert = (iq_bytes + 287) / 288;
        const uint64_t slot_bytes = align_up(per_expert * uint64_t(opt.iq_chunk));
        iq0_bytes = uint64_t(opt.iq_nbuf) * slot_bytes;
    }
    std::vector<std::pair<const char*, uint64_t>> sizes = {
        {"residual", t * 4 * 4096 * 2}, {"x", t * 4096 * 2}, {"embedding", t * 4096 * 2}, {"y", t * 4096 * 4},
        {"coeff", t * 20 * 4 + 512}, {"route", t * 8 * 8 * 4 + 65536}, {"iq0", iq0_bytes}};
    if (opt.faces == 2) sizes.push_back({"iq1", iq_bytes});
    sizes.push_back({"moe_weights", uint64_t(2) * uint64_t(opt.moe_chunk) *
                                        (uint64_t(3) * 4096 * 2048 + (uint64_t(2048) * 2 + 4096) * 4)});
    sizes.push_back({"weights", opt.weights});
    sizes.push_back({"raw", opt.raw});
    sizes.push_back({"scratch", opt.scratch});
    sizes.push_back({"meta", 8 * kMiB});
    sizes.push_back({"states", kda * align_up((uint64_t(64) * 128 * 128 + uint64_t(9) * 64 * 128) * 4)});
    const uint64_t kv_per_layer = opt.kv_in_place
        ? align_up(uint64_t(2) * 8 * 128 * 2)  // 4096 B/layer: raw_key (2048 B) + raw_gate (2048 B) only
        : align_up(c * 512 * 2 + (c / 4) * 128 * 2 + uint64_t(2) * 8 * 128 * 2);
    sizes.push_back({"kv", mla * kv_per_layer});
    DeviceLayout out;
    out.tokens = tokens;
    out.context = context;
    uint64_t offset = 0;
    for (const auto& s : sizes) {
        offset = align_up(offset);
        out.regions.push_back(Region{s.first, offset, align_up(s.second)});
        offset += align_up(s.second);
    }
    out.arena_bytes = align_up(offset);
    out.external_plan_bytes = opt.plan_bytes;
    out.reserved_peak_bytes = out.arena_bytes + opt.plan_bytes;
    out.tile = opt.tile;
    out.row_window = opt.row_window;
    out.iq_chunk = opt.iq_chunk;
    out.iq_nbuf = opt.iq_nbuf;
    out.moe_chunk = opt.moe_chunk;
    out.kv_in_place = opt.kv_in_place;
    return out;
}

/// layout.py:41-58 resident_passes(tokens, borrow_gib, ...) with the cap in bytes (Python: int(borrow_gib * GiB)).
/// The largest 64-token multiple (<= 65,536) whose reserved peak fits the cap, else the largest 1..63; the passes are
/// [maximum] * (tokens / maximum) + [tokens % maximum].  Throws when one token does not fit.
inline std::vector<int> resident_passes(int64_t tokens, uint64_t cap_bytes, uint64_t iq_bytes, const std::vector<Layer>& layers,
                                        const LayoutOptions& opt = LayoutOptions{}) {
    if (tokens < 1 || tokens > (int64_t(1) << 31) - 4) throw std::invalid_argument("invalid request");
    const int64_t context = int64_t(align_up(uint64_t(tokens), 4));
    auto fits = [&](int64_t n) { return device_layout(n, context, iq_bytes, layers, opt).reserved_peak_bytes <= cap_bytes; };
    int64_t lo = 0, hi = std::min<int64_t>(1024, (tokens + 63) / 64);
    while (lo < hi) {
        const int64_t mid = (lo + hi + 1) / 2;
        if (fits(std::min<int64_t>(tokens, mid * 64))) lo = mid;
        else hi = mid - 1;
    }
    int64_t maximum = 0;
    if (lo == 0) {
        int64_t left = 0, right = std::min<int64_t>(tokens, 63);
        while (left < right) {
            const int64_t mid = (left + right + 1) / 2;
            if (fits(mid)) left = mid;
            else right = mid - 1;
        }
        if (!left) throw std::runtime_error("resident fixed allocations + one token exceed borrowed VRAM");
        maximum = left;
    } else {
        maximum = std::min<int64_t>(tokens, lo * 64);
    }
    std::vector<int> passes(size_t(tokens / maximum), int(maximum));
    if (tokens % maximum) passes.push_back(int(tokens % maximum));
    return passes;
}

// ------------------------------------------------------------------------------------------------- pack metadata
namespace json {

/// Strict JSON (the parser of src/glm/model.cpp: exact number literals, UTF-8 strings, \u escapes with surrogate
/// pairs, duplicate keys refused).  Numbers keep their literal; as_int64 / as_double convert.
struct Value {
    enum Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Null;
    std::string text;                                           // string contents, number literal, "true" / "false"
    std::vector<Value> items;
    std::map<std::string, Value> fields;
    const Value* find(const std::string& key) const {
        if (kind != Object) return nullptr;
        const auto it = fields.find(key);
        return it == fields.end() ? nullptr : &it->second;
    }
    const Value& at(const std::string& key) const {
        const Value* v = find(key);
        if (!v) throw std::runtime_error("missing JSON field: " + key);
        return *v;
    }
};

class Parser {
public:
    explicit Parser(const std::string& text) : s_(text) {}
    Value parse() {
        Value v = value(0);
        ws();
        if (p_ != s_.size()) throw std::runtime_error("trailing JSON data");
        return v;
    }

private:
    const std::string& s_;
    size_t p_ = 0;
    static void need(bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("JSON: ") + what);
    }
    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    bool take(char c) {
        ws();
        if (p_ < s_.size() && s_[p_] == c) { ++p_; return true; }
        return false;
    }
    unsigned hex4() {
        unsigned n = 0;
        for (int i = 0; i < 4; ++i) {
            need(p_ < s_.size(), "truncated unicode escape");
            const char c = s_[p_++];
            const int h = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            need(h >= 0, "invalid unicode escape");
            n = n * 16 + unsigned(h);
        }
        return n;
    }
    static void utf8(std::string& out, unsigned c) {
        if (c < 0x80) out += char(c);
        else if (c < 0x800) { out += char(0xC0 | (c >> 6)); out += char(0x80 | (c & 63)); }
        else if (c < 0x10000) { out += char(0xE0 | (c >> 12)); out += char(0x80 | ((c >> 6) & 63)); out += char(0x80 | (c & 63)); }
        else {
            out += char(0xF0 | (c >> 18)); out += char(0x80 | ((c >> 12) & 63));
            out += char(0x80 | ((c >> 6) & 63)); out += char(0x80 | (c & 63));
        }
    }
    std::string string() {
        need(take('"'), "expected string");
        std::string out;
        while (p_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[p_++]);
            if (c == '"') return out;
            need(c >= 32, "control character in string");
            if (c != '\\') { out += char(c); continue; }
            need(p_ < s_.size(), "truncated escape");
            const char e = s_[p_++];
            switch (e) {
            case '"': case '\\': case '/': out += e; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                unsigned cp = hex4();
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    need(p_ + 2 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u', "missing low surrogate");
                    p_ += 2;
                    const unsigned low = hex4();
                    need(low >= 0xDC00 && low <= 0xDFFF, "invalid low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                } else {
                    need(cp < 0xDC00 || cp > 0xDFFF, "unpaired low surrogate");
                }
                utf8(out, cp);
                break;
            }
            default: throw std::runtime_error("JSON: invalid escape");
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }
    Value value(int depth) {
        need(depth <= 64, "nesting too deep");
        ws();
        need(p_ < s_.size(), "truncated");
        Value v;
        const char c = s_[p_];
        if (c == '{') {
            ++p_;
            v.kind = Value::Object;
            if (take('}')) return v;
            do {
                ws();
                std::string k = string();
                need(take(':'), "expected ':'");
                Value item = value(depth + 1);
                if (!v.fields.emplace(k, std::move(item)).second) throw std::runtime_error("duplicate JSON key: " + k);
            } while (take(','));
            need(take('}'), "expected '}'");
        } else if (c == '[') {
            ++p_;
            v.kind = Value::Array;
            if (take(']')) return v;
            do { v.items.push_back(value(depth + 1)); } while (take(','));
            need(take(']'), "expected ']'");
        } else if (c == '"') {
            v.kind = Value::String;
            v.text = string();
        } else if (c == 't' || c == 'f' || c == 'n') {
            const std::string lit = c == 't' ? "true" : c == 'f' ? "false" : "null";
            need(s_.compare(p_, lit.size(), lit) == 0, "invalid literal");
            p_ += lit.size();
            v.kind = lit == "null" ? Value::Null : Value::Bool;
            v.text = lit;
        } else if (s_.compare(p_, 3, "NaN") == 0 || s_.compare(p_, 8, "Infinity") == 0 || s_.compare(p_, 9, "-Infinity") == 0) {
            // Python's json.dumps writes these by default (allow_nan=True) and json.loads reads them back
            v.kind = Value::Number;
            v.text = s_[p_] == 'N' ? "NaN" : s_[p_] == 'I' ? "Infinity" : "-Infinity";
            p_ += v.text.size();
        } else {
            v.kind = Value::Number;
            const size_t start = p_;
            if (s_[p_] == '-') ++p_;
            need(p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9', "invalid number");
            if (s_[p_] == '0') ++p_;
            else while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            if (p_ < s_.size() && s_[p_] == '.') {
                const size_t d = ++p_;
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
                need(p_ > d, "missing fraction digits");
            }
            if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
                ++p_;
                if (p_ < s_.size() && (s_[p_] == '-' || s_[p_] == '+')) ++p_;
                const size_t d = p_;
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
                need(p_ > d, "missing exponent digits");
            }
            v.text = s_.substr(start, p_ - start);
        }
        return v;
    }
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

/// An integer literal (Python json: an int).  Throws for floats, other kinds and out-of-range values.
inline int64_t as_int64(const Value& v) {
    if (v.kind != Value::Number || v.text.find_first_of(".eE") != std::string::npos)
        throw std::runtime_error("expected a JSON integer");
    int64_t n = 0;
    const auto r = std::from_chars(v.text.data(), v.text.data() + v.text.size(), n);
    if (r.ec != std::errc() || r.ptr != v.text.data() + v.text.size()) throw std::runtime_error("JSON integer out of range: " + v.text);
    return n;
}
inline double as_double(const Value& v) {
    if (v.kind != Value::Number) throw std::runtime_error("expected a JSON number");
    if (v.text == "NaN") return std::numeric_limits<double>::quiet_NaN();
    if (v.text == "Infinity") return std::numeric_limits<double>::infinity();
    if (v.text == "-Infinity") return -std::numeric_limits<double>::infinity();
    size_t used = 0;
    const double d = std::stod(v.text, &used);
    if (used != v.text.size()) throw std::runtime_error("JSON number: " + v.text);
    return d;
}
inline const std::string& as_string(const Value& v) {
    if (v.kind != Value::String) throw std::runtime_error("expected a JSON string");
    return v.text;
}
/// Python `value == x` for a JSON number against a small integer / exact float (int 3 == float 3.0); false otherwise.
inline bool number_equals(const Value& v, double x) { return v.kind == Value::Number && as_double(v) == x; }

}  // namespace json

namespace detail {
inline bool starts_with(const std::string& s, const char* p) {
    const size_t n = std::char_traits<char>::length(p);
    return s.size() >= n && s.compare(0, n, p) == 0;
}
inline bool ends_with(const std::string& s, const char* p) {
    const size_t n = std::char_traits<char>::length(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}
// W150-GAMMA0C3: u8string() is std::u8string under C++20 (the serve target); the same UTF-8 bytes as std::string in both
inline std::string path_text(const std::filesystem::path& p) {
    const auto u = p.u8string();
    return std::string(u.begin(), u.end());
}
inline std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path_text(p));
    std::ostringstream s;
    s << f.rdbuf();
    if (f.bad()) throw std::runtime_error("read error: " + path_text(p));
    return s.str();
}
inline std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t p = 0;
    for (;;) {
        const size_t q = s.find(sep, p);
        out.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return out;
}
/// Python int() of a machine-written cell: optional sign, ASCII digits (leading zeros allowed).
inline int64_t py_int(const std::string& s) {
    size_t i = 0;
    bool negative = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) { negative = s[i] == '-'; ++i; }
    if (i == s.size()) throw std::runtime_error("invalid integer: '" + s + "'");
    uint64_t v = 0;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') throw std::runtime_error("invalid integer: '" + s + "'");
        if (v > (uint64_t(INT64_MAX) - 9) / 10) throw std::runtime_error("integer out of range: " + s);
        v = v * 10 + uint64_t(c - '0');
    }
    return negative ? -int64_t(v) : int64_t(v);
}
/// csv.DictReader(delimiter='\t') for the pack's machine-written TSV: the first row names the columns, '\n' or '\r\n',
/// blank lines skipped.  A cell that starts with '"' (csv quoting) is refused instead of re-implementing csv quoting;
/// a row whose cell count differs from the header is refused (DictReader would pad / collect it).
inline std::vector<std::vector<std::string>> read_tsv(const std::string& text, std::vector<std::string>& header) {
    std::vector<std::vector<std::string>> rows;
    header.clear();
    bool have_header = false;
    size_t p = 0;
    while (p < text.size()) {
        const size_t e = text.find('\n', p);
        std::string line = text.substr(p, e == std::string::npos ? std::string::npos : e - p);
        p = e == std::string::npos ? text.size() : e + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> cells = split(line, '\t');
        for (const auto& cell : cells)
            if (!cell.empty() && cell[0] == '"') throw std::runtime_error("TSV: quoted cell (csv quoting is not supported)");
        if (!have_header) { header = std::move(cells); have_header = true; continue; }
        if (cells.size() != header.size())
            throw std::runtime_error("TSV: a row has " + std::to_string(cells.size()) + " cells, the header " + std::to_string(header.size()));
        rows.push_back(std::move(cells));
    }
    if (!have_header) throw std::runtime_error("TSV: empty");
    return rows;
}
}  // namespace detail

/// program.py:22-24 kind(): 2 = the router (ffn_gate_inp), 1 = a BF16 control tensor (CONTROL), 0 = the rest.
inline int tensor_kind(const std::string& name) {
    if (detail::ends_with(name, "ffn_gate_inp.weight")) return 2;
    static const char* const control[] = {
        "hc_attn_fn.weight", "hc_ffn_fn.weight", "ssm_beta.weight", "ssm_f_a.weight", "ssm_f_b.weight",
        "ssm_g_a.weight", "ssm_g_b.weight", "indexer.attn_k.weight", "indexer.attn_q_b.weight",
        "indexer_compressor_gate.weight", "attn_k_b.weight", "attn_v_b.weight", "nextn.eh_proj.weight"};
    for (const char* c : control)
        if (detail::ends_with(name, c)) return 1;
    return 0;
}

/// One glm_tensors.tsv row as program.py keeps it (int columns converted, the shard's path attached, kind()).
struct Tensor {
    std::string name;
    int64_t type = 0;
    int64_t ne[4] = {0, 0, 0, 0};
    int64_t offset = 0;
    int64_t bytes = 0;
    int kind = 0;
    std::string shard;
    std::string path;
};

/// program.py:27-51 metadata(pack): built once (at open), the T rows of every program come from here.
struct ModelTable {
    std::string pack;
    std::vector<Layer> layers;                                  // 45 main layers (index == position)
    std::vector<Tensor> tensors;                                // dict order: first occurrence of a name, last row's values
    uint64_t iq_bytes = 0;                                      // max over L 3..44 of the routed (_exps) bytes = one IQ face
    std::string sha256_model_json, sha256_tensors_tsv, sha256_experts_tsv;   // program.json pack_header_sha256
    std::vector<std::string> t_rows;                            // the T lines (no newline) of the full trunk, built once
};

inline void check_selected(const std::vector<int>& selected) {
    // program.py:66
    if (selected.empty()) throw std::invalid_argument("selected layers");
    for (size_t i = 0; i < selected.size(); ++i)
        if (selected[i] < 0 || selected[i] > kMainLayers - 1 || (i && selected[i] <= selected[i - 1]))
            throw std::invalid_argument("selected layers");
}
inline std::vector<Layer> select_layers(const std::vector<Layer>& layers, const std::vector<int>& selected) {
    check_selected(selected);
    std::vector<Layer> out;
    for (int L : selected) {
        if (size_t(L) >= layers.size()) throw std::invalid_argument("selected layer outside the layer table");
        out.push_back(layers[size_t(L)]);
    }
    return out;
}

/// The T lines of program.py:74-79 for `selected` (+ the NextN block 45): skip v.*, skip blk.<L>.* outside the
/// selection, refuse a path with a tab or a line break (program.py refuses tab / '\n'; '\r' is refused here as well).
inline std::vector<std::string> model_t_rows(const ModelTable& m, const std::vector<int>& selected) {
    check_selected(selected);
    std::vector<std::string> out;
    for (const auto& t : m.tensors) {
        if (detail::starts_with(t.name, "v.")) continue;
        if (detail::starts_with(t.name, "blk.")) {
            const size_t a = t.name.find('.'), b = t.name.find('.', a + 1);
            const int64_t L = detail::py_int(t.name.substr(a + 1, b == std::string::npos ? std::string::npos : b - a - 1));
            if (L != kNextNLayer && std::find(selected.begin(), selected.end(), L) == selected.end()) continue;
        }
        if (t.path.find_first_of("\t\n\r") != std::string::npos) throw std::runtime_error("invalid tensor path");
        std::string row = "T\t" + t.name + "\t" + std::to_string(t.type);
        for (int k = 0; k < 4; ++k) row += "\t" + std::to_string(t.ne[k]);
        row += "\t" + std::to_string(t.offset) + "\t" + std::to_string(t.bytes) + "\t" + std::to_string(t.kind) + "\t" + t.path;
        out.push_back(std::move(row));
    }
    return out;
}

/// program.py metadata() from the three files' bytes (load_model_table reads them).  Throws std::runtime_error with
/// program.py's messages ('unsupported full model dimensions', 'unsupported fixed kernel dimension: <k>', ...).
inline ModelTable build_model_table(const std::string& pack, const std::string& model_json, const std::string& tensors_tsv,
                                    const std::string& experts_tsv) {
    ModelTable m;
    m.pack = pack;
    m.sha256_model_json = prefix_sha256(model_json.data(), model_json.size());
    m.sha256_tensors_tsv = prefix_sha256(tensors_tsv.data(), tensors_tsv.size());
    m.sha256_experts_tsv = prefix_sha256(experts_tsv.data(), experts_tsv.size());
    const json::Value model = json::parse(model_json);
    const json::Value& hp = model.at("hparams");
    // program.py:29-30
    if (!json::number_equals(hp.at("main_block_count"), 45) || !json::number_equals(hp.at("block_count"), 46) ||
        !json::number_equals(hp.at("embedding_length"), 4096) || !json::number_equals(hp.at("attention_head_count"), 64))
        throw std::runtime_error("unsupported full model dimensions");
    // program.py:31-36
    static const std::pair<const char*, int> fixed[] = {
        {"rope_dimension_count", 0}, {"leading_dense_block_count", 3}, {"kda_head_dim", 128}, {"attention_kv_lora_rank", 512},
        {"attention_key_length_mla", 256}, {"attention_indexer_head_count", 32}, {"attention_indexer_key_length", 128},
        {"attention_indexer_top_k", 2048}, {"hyper_connection_count", 4}, {"hyper_connection_sinkhorn_iterations", 20},
        {"expert_count", 288}, {"expert_used_count", 8}};
    for (const auto& f : fixed)
        if (!json::number_equals(hp.at(f.first), f.second)) throw std::runtime_error(std::string("unsupported fixed kernel dimension: ") + f.first);
    // program.py:37-39
    static const std::pair<const char*, double> expected[] = {
        {"attention_layer_norm_rms_epsilon", 1e-5}, {"attention_layer_norm_epsilon", 1e-6}, {"kda_gate_lower_bound", -5.0},
        {"expert_weights_scale", 2.5}};
    for (const auto& e : expected) {
        const double got = json::as_double(hp.at(e.first)), want = e.second;
        if (!(std::fabs(got - want) <= std::max<double>(std::fabs(want) * 1e-6, 1e-12)))
            throw std::runtime_error(std::string("unsupported model hyperparameter: ") + e.first);
    }
    // program.py:40 (a repeated shard name: the last one wins, as in the dict comprehension)
    // Resolve relative shard paths (e.g. "../../models/...") against pack_dir to match model.cpp,
    // while keeping already-absolute paths (including Windows drive paths on POSIX) byte-for-byte intact.
    auto is_abs_path = [](const std::string& p) -> bool {
        if (p.empty()) return false;
        if (p[0] == '/' || p[0] == '\\') return true;
        if (p.size() >= 3 && ((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) &&
            p[1] == ':' && (p[2] == '/' || p[2] == '\\')) return true;
        return false;
    };
    const std::filesystem::path pack_dir = pack.empty() ? std::filesystem::path{} : std::filesystem::u8path(pack);
    std::map<std::string, std::string> shards;
    const json::Value& shard_list = model.at("shards");
    if (shard_list.kind != json::Value::Array) throw std::runtime_error("glm_model.json: shards is not a list");
    for (const auto& s : shard_list.items) {
        std::string sp = json::as_string(s.at("path"));
        if (!pack.empty() && !sp.empty() && !is_abs_path(sp)) {
            std::error_code ec;
            std::filesystem::path joined = (pack_dir / std::filesystem::u8path(sp)).lexically_normal();
            std::filesystem::path abs = std::filesystem::absolute(joined, ec);
            const auto u8 = (ec ? joined : abs).generic_u8string();
            sp.assign(reinterpret_cast<const char*>(u8.data()), u8.size());
        }
        shards[json::as_string(s.at("name"))] = std::move(sp);
    }
    // program.py:41-45
    std::vector<std::string> header;
    const auto rows = detail::read_tsv(tensors_tsv, header);
    auto column = [&](const char* name) {
        const auto it = std::find(header.begin(), header.end(), std::string(name));
        if (it == header.end()) throw std::runtime_error(std::string("glm_tensors.tsv: no column ") + name);
        return size_t(it - header.begin());
    };
    const size_t c_name = column("name"), c_type = column("type"), c_offset = column("offset"), c_bytes = column("bytes"),
                 c_shard = column("shard");
    const size_t c_ne[4] = {column("ne0"), column("ne1"), column("ne2"), column("ne3")};
    std::map<std::string, size_t> slot;
    for (const auto& r : rows) {
        Tensor t;
        t.name = r[c_name];
        t.type = detail::py_int(r[c_type]);
        for (int k = 0; k < 4; ++k) t.ne[k] = detail::py_int(r[c_ne[k]]);
        t.offset = detail::py_int(r[c_offset]);
        t.bytes = detail::py_int(r[c_bytes]);
        t.shard = r[c_shard];
        const auto sh = shards.find(t.shard);
        if (sh == shards.end()) throw std::runtime_error("glm_tensors.tsv: unknown shard " + t.shard);
        t.path = sh->second;
        t.kind = tensor_kind(t.name);
        const auto at = slot.emplace(t.name, m.tensors.size());
        if (at.second) m.tensors.push_back(std::move(t));
        else m.tensors[at.first->second] = std::move(t);
    }
    // program.py:46-48
    const json::Value& kv = hp.at("attention_head_count_kv");
    if (kv.kind != json::Value::Array || kv.items.size() < size_t(kMainLayers))
        throw std::runtime_error("glm_model.json: attention_head_count_kv has fewer than 45 entries");
    const double dense = json::as_double(hp.at("leading_dense_block_count"));
    int kda = 0;
    for (int L = 0; L < kMainLayers; ++L) {
        const bool is_kda = json::number_equals(kv.items[size_t(L)], 0);
        m.layers.push_back(Layer{L, is_kda, double(L) < dense});
        kda += is_kda ? 1 : 0;
    }
    if (kda != 34) throw std::runtime_error("34 KDA / 11 MLA required");
    // program.py:49-50
    int64_t iq = 0;
    for (int L = 3; L < kMainLayers; ++L) {
        const std::string prefix = "blk." + std::to_string(L) + ".";
        int64_t total = 0;
        for (const auto& t : m.tensors)
            if (detail::starts_with(t.name, prefix.c_str()) && t.name.find("_exps.weight") != std::string::npos) total += t.bytes;
        iq = std::max<int64_t>(iq, total);
    }
    m.iq_bytes = uint64_t(iq);
    m.t_rows = model_t_rows(m, all_main_layers());
    return m;
}

/// metadata(pack) from the pack directory (UTF-8 path).  false + err on any refusal; out is untouched then.
inline bool load_model_table(const std::string& pack_dir, ModelTable& out, std::string& err) {
    try {
        const std::filesystem::path dir = std::filesystem::u8path(pack_dir);
        ModelTable m = build_model_table(pack_dir, detail::read_file(dir / "glm_model.json"), detail::read_file(dir / "glm_tensors.tsv"),
                                         detail::read_file(dir / "glm_experts.tsv"));
        out = std::move(m);
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("fast prefill model table (") + pack_dir + "): " + e.what();
        return false;
    }
}

// ------------------------------------------------------------------------------------------------- model.tsv
/// Line ends of the written file.  python_text = what program.py's Path.write_text writes on this platform: "\r\n" on
/// Windows (the w143 model.tsv files: 1,474 CR for 1,474 LF), "\n" elsewhere.  The DLL's Index reads both.
enum class Newline { python_text, lf, crlf };
inline const char* newline_chars(Newline nl) {
#ifdef _WIN32
    return nl == Newline::lf ? "\n" : "\r\n";
#else
    return nl == Newline::crlf ? "\r\n" : "\n";
#endif
}

/// program.py:70-73: the magic, the R rows, the A row, the L rows of `selected` (layers[L] = metadata()['layers'][L]).
inline std::vector<std::string> model_head_rows(const DeviceLayout& lay, const std::vector<Layer>& layers, const std::vector<int>& selected) {
    check_selected(selected);
    std::vector<std::string> v{kModelTsvMagic};
    for (const auto& r : lay.regions) v.push_back("R\t" + r.name + "\t" + std::to_string(r.offset) + "\t" + std::to_string(r.bytes));
    v.push_back("A\t" + std::to_string(lay.arena_bytes) + "\t" + std::to_string(lay.external_plan_bytes) + "\t" +
                std::to_string(lay.tile) + "\t" + std::to_string(lay.row_window));
    if (lay.iq_chunk > 0)
        v.push_back("C\t" + std::to_string(lay.iq_chunk) + "\t" + std::to_string(lay.iq_nbuf));
    for (int L : selected) {
        if (size_t(L) >= layers.size()) throw std::invalid_argument("selected layer outside the layer table");
        const Layer& l = layers[size_t(L)];
        v.push_back("L\t" + std::to_string(L) + "\t" + (l.kda ? "1" : "0") + "\t" + (l.dense ? "1" : "0"));
    }
    return v;
}

/// The bytes program.py writes to model.tsv ('\n'.join(lines) + '\n' through write_text) for this layout.
inline std::string render_model_tsv(const ModelTable& table, const DeviceLayout& lay, const std::vector<int>& selected,
                                    Newline nl = Newline::python_text) {
    const char* eol = newline_chars(nl);
    std::string out;
    for (const auto& l : model_head_rows(lay, table.layers, selected)) { out += l; out += eol; }
    if (selected == all_main_layers() && !table.t_rows.empty()) {
        for (const auto& l : table.t_rows) { out += l; out += eol; }
    } else {
        for (const auto& l : model_t_rows(table, selected)) { out += l; out += eol; }
    }
    return out;
}

/// Writes render_model_tsv() to `path` (UTF-8 path; overwrites, as Path.write_text).  false + err on failure.
inline bool write_model_tsv(const std::string& path, const ModelTable& table, const DeviceLayout& lay, const std::vector<int>& selected,
                            std::string& err, Newline nl = Newline::python_text) {
    try {
        const std::string text = render_model_tsv(table, lay, selected, nl);
        std::ofstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::trunc);
        if (!f) { err = "fast prefill program: cannot create " + path; return false; }
        f.write(text.data(), std::streamsize(text.size()));
        f.close();
        if (!f) { err = "fast prefill program: write failed " + path; return false; }
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("fast prefill program: ") + e.what();
        return false;
    }
}

// ------------------------------------------------------------------------------------------------- per request
/// One request's plan: the passes, the layout of the largest pass (context = align(tokens, 4)) and the span to lend.
struct PlanResult {
    bool ok = false;
    std::string err;
    int64_t tokens = 0;
    int64_t context = 0;
    std::vector<int> passes;
    DeviceLayout layout;
    uint64_t arena_bytes = 0;
    uint64_t plan_bytes = 0;                                    // A row field 2 (LtPlan workspaces after the arena)
    uint64_t need_bytes = 0;                                    // align(arena + plan_bytes, 256) = PrefixBorrow::bytes
    int iq_chunk = 0;                                           // 0: full iq0; 16 or 8: chunk-streamed iq0
    bool kv_in_place = false;                                   // R7.4 Phase 2C: true when latent/pooled live in engine KV
    std::string tier;                                           // selected layout tier name
};

/// The program writer gamma0 keeps from open (one ModelTable, the LayoutOptions); plan() and write_program() per
/// request.  Full main trunk only (the DLL's borrowed entry requires layers 0..44).  Never throws from plan().
class ProgramWriter {
public:
    ProgramWriter() = default;
    ProgramWriter(ModelTable table, const LayoutOptions& opt) : table_(std::move(table)), opt_(opt) { check_layout_options(opt_); }

    bool open(const std::string& pack_dir, const LayoutOptions& opt, std::string& err) {
        try { check_layout_options(opt); }
        catch (const std::exception& e) { err = e.what(); return false; }
        ModelTable t;
        if (!load_model_table(pack_dir, t, err)) return false;
        table_ = std::move(t);
        opt_ = opt;
        return true;
    }
    bool ready() const { return table_.layers.size() == size_t(kMainLayers) && table_.iq_bytes > 0; }
    const ModelTable& table() const { return table_; }
    const LayoutOptions& options() const { return opt_; }

    /// Tiered automatic selection (Phase 1 + Phase 2A/2B + R7.4 Phase 2C kv_in_place + Opus 5.5 P1-2):
    ///   - DLL v1 (faces != 1 or plan_bytes != 32 MiB): strictly opt_ only (100% frozen).
    ///   - DLL v2/v3 (faces == 1, plan_bytes == 32 MiB):
    ///       * SEIDAN_FASTPF_FORCE_TIER (or explicit force_tier): forces exact tier (v2_default, lowmem_v2_mid,
    ///         lowmem_v2_min, chunk_iq_c16, chunk_iq_c8); chunk_iq_* requires allow_chunk_iq.
    ///       * SEIDAN_FASTPF_FORCE_CHUNK_IQ=16|8 (or explicit force_chunk_iq): forces chunk_iq_c16 or chunk_iq_c8
    ///         when allow_chunk_iq is true (refuses with chunk_iq_unsupported otherwise).
    ///       * Auto (default):
    ///         - With neither chunk_iq nor kv_in_place allowed: first-fit <= max_passes across Tier 0 -> Tier 1
    ///           (legacy order).
    ///         - With chunk_iq or kv_in_place allowed: Tier 0 (v2_default) immediately when it reaches min_passes (32GB
    ///           stays Tier 0); otherwise fewest passes among fitting tiers <= max_passes, ties broken in tier order
    ///           (so 24GB Q2 100K picks 2-pass chunk_iq_c8 over 3-pass chunk_iq_c16, and 16GB 16K keeps 1-pass c16).
    ///         - If all fitting tiers exceed max_passes, returns the fitting tier with the fewest passes.
    PlanResult plan_tiered(int64_t tokens, uint64_t lend_cap_bytes, bool allow_chunk_iq, int max_passes = 8,
                           int force_chunk_iq = -2, bool allow_kv_in_place = false,
                           ForceTier force_tier = ForceTier::Unset) const {
        if (force_tier == ForceTier::Unset) force_tier = env_force_tier();
        if (force_chunk_iq == -2) force_chunk_iq = env_force_chunk_iq();
        if (opt_.faces != 1 || opt_.plan_bytes != kWorkspaceBytes) {
            return plan_single(tokens, lend_cap_bytes, opt_, "v1");
        }
        auto with_kvip = [&](LayoutOptions o) {
            if (allow_kv_in_place) o.kv_in_place = true;
            return o;
        };
        if (force_tier == ForceTier::Invalid) {
            PlanResult r;
            r.tokens = tokens;
            r.err = "fast prefill plan: invalid SEIDAN_FASTPF_FORCE_TIER (expected v2_default, lowmem_v2_mid, lowmem_v2_min, chunk_iq_c16, or chunk_iq_c8)";
            return r;
        }
        if (force_tier != ForceTier::Auto) {
            if ((force_tier == ForceTier::ChunkIqC16 || force_tier == ForceTier::ChunkIqC8) && !allow_chunk_iq) {
                PlanResult r;
                r.tokens = tokens;
                r.err = "fast prefill plan: chunk_iq_unsupported (SEIDAN_FASTPF_FORCE_TIER requires chunk-IQ DLL)";
                return r;
            }
            switch (force_tier) {
            case ForceTier::V2Default:   return plan_single(tokens, lend_cap_bytes, with_kvip(opt_), "v2_default");
            case ForceTier::LowmemV2Mid: return plan_single(tokens, lend_cap_bytes, with_kvip(layout_options_lowmem_v2_mid()), "lowmem_v2_mid");
            case ForceTier::LowmemV2Min: return plan_single(tokens, lend_cap_bytes, with_kvip(layout_options_lowmem_v2_min()), "lowmem_v2_min");
            case ForceTier::ChunkIqC16:  return plan_single(tokens, lend_cap_bytes, with_kvip(layout_options_chunk_iq_c16()), "chunk_iq_c16");
            case ForceTier::ChunkIqC8:   return plan_single(tokens, lend_cap_bytes, with_kvip(layout_options_chunk_iq_c8()), "chunk_iq_c8");
            default: break;
            }
        }
        if (force_chunk_iq == -1) {
            PlanResult r;
            r.tokens = tokens;
            r.err = "fast prefill plan: invalid SEIDAN_FASTPF_FORCE_CHUNK_IQ (expected 0, 8, or 16)";
            return r;
        }
        if (force_chunk_iq != 0) {
            if (!allow_chunk_iq) {
                PlanResult r;
                r.tokens = tokens;
                r.err = "fast prefill plan: chunk_iq_unsupported (SEIDAN_FASTPF_FORCE_CHUNK_IQ requires chunk-IQ DLL)";
                return r;
            }
            if (force_chunk_iq == 16) return plan_single(tokens, lend_cap_bytes, with_kvip(layout_options_chunk_iq_c16()), "chunk_iq_c16");
            if (force_chunk_iq == 8) return plan_single(tokens, lend_cap_bytes, with_kvip(layout_options_chunk_iq_c8()), "chunk_iq_c8");
        }
        std::vector<std::pair<const char*, LayoutOptions>> tiers;
        tiers.push_back({"v2_default", with_kvip(opt_)});
        if (opt_.iq_chunk == 0) {
            tiers.push_back({"lowmem_v2_mid", with_kvip(layout_options_lowmem_v2_mid())});
            tiers.push_back({"lowmem_v2_min", with_kvip(layout_options_lowmem_v2_min())});
            if (allow_chunk_iq) {
                tiers.push_back({"chunk_iq_c16", with_kvip(layout_options_chunk_iq_c16())});
                tiers.push_back({"chunk_iq_c8", with_kvip(layout_options_chunk_iq_c8())});
            }
        }
        const size_t min_passes = tokens > 0 ? size_t((tokens + kMaxPassTokens - 1) / kMaxPassTokens) : size_t(1);
        PlanResult best_in_budget, best_over, last_fail;
        for (size_t idx = 0; idx < tiers.size(); ++idx) {
            const auto& cand = tiers[idx];
            PlanResult r = plan_single(tokens, lend_cap_bytes, cand.second, cand.first);
            if (r.ok) {
                const bool in_budget = max_passes <= 0 || int(r.passes.size()) <= max_passes;
                if (in_budget) {
                    if (!allow_chunk_iq && !allow_kv_in_place) return r;
                    if (idx == 0 && r.passes.size() <= min_passes) return r;  // 32GB stays Tier 0
                    if (!best_in_budget.ok || r.passes.size() < best_in_budget.passes.size()) {
                        best_in_budget = std::move(r);
                        if (best_in_budget.passes.size() <= min_passes) return best_in_budget;
                    }
                } else {
                    if (!best_over.ok || r.passes.size() < best_over.passes.size()) best_over = std::move(r);
                }
            } else {
                last_fail = std::move(r);
                if (last_fail.err.find("prompt length") != std::string::npos ||
                    last_fail.err.find("no model table") != std::string::npos) {
                    return last_fail;
                }
            }
        }
        if (best_in_budget.ok) return best_in_budget;
        return best_over.ok ? best_over : last_fail;
    }

    PlanResult plan(int64_t tokens, uint64_t lend_cap_bytes) const {
        return plan_tiered(tokens, lend_cap_bytes, false, 8);
    }
    PlanResult plan(int64_t tokens, uint64_t lend_cap_bytes, const LayoutOptions& opt) const {
        const char* name = opt.iq_chunk == 16 ? "chunk_iq_c16"
                         : opt.iq_chunk == 8  ? "chunk_iq_c8"
                         : opt.faces == 2     ? "v1"
                         : opt.tile <= 256    ? "lowmem_v2_min"
                         : opt.tile <= 512    ? "lowmem_v2_mid" : "v2_default";
        return plan_single(tokens, lend_cap_bytes, opt, name);
    }
    bool write_program(const std::string& model_tsv_path, const PlanResult& p, std::string& err, Newline nl = Newline::python_text) const {
        if (!p.ok) { err = "fast prefill program: the plan is not ok (" + p.err + ")"; return false; }
        return write_model_tsv(model_tsv_path, table_, p.layout, all_main_layers(), err, nl);
    }

private:
    PlanResult plan_single(int64_t tokens, uint64_t lend_cap_bytes, const LayoutOptions& opt, const char* tier_name) const {
        PlanResult r;
        r.tokens = tokens;
        try {
            if (!ready()) throw std::runtime_error("no model table (open the pack first)");
            if (tokens < 1 || tokens > kMaxTotalTokens) throw std::invalid_argument("prompt length outside 1..262144 (request.h kMaxTotal)");
            r.passes = resident_passes(tokens, lend_cap_bytes, table_.iq_bytes, table_.layers, opt);
            r.context = int64_t(align_up(uint64_t(tokens), 4));
            const int largest = *std::max_element(r.passes.begin(), r.passes.end());
            r.layout = device_layout(largest, r.context, table_.iq_bytes, table_.layers, opt);
            r.arena_bytes = r.layout.arena_bytes;
            r.plan_bytes = r.layout.external_plan_bytes;
            r.need_bytes = align_up(r.arena_bytes + r.plan_bytes);
            r.iq_chunk = r.layout.iq_chunk;
            r.kv_in_place = r.layout.kv_in_place;
            r.tier = tier_name ? tier_name : "";
            if (r.need_bytes > lend_cap_bytes) throw std::runtime_error("plan exceeds the lend cap");
            r.ok = true;
        } catch (const std::exception& e) {
            r = PlanResult{};
            r.tokens = tokens;
            r.err = std::string("fast prefill plan: ") + e.what();
        }
        return r;
    }
    ModelTable table_;
    LayoutOptions opt_;
};

}  // namespace strata::glm::fastpf
