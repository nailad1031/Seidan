// include/strata/glm/fast_weight_table.hpp (opt-in, default OFF): the table of resident weights the engine lends to a
// prefix DLL v3.3 (p2_prefix_bind_weights_v33, feature WEIGHTS).  Host only: no CUDA headers, no Windows headers.
//
// The engine describes each tensor it already holds (device bytes as uploaded, the BF16 it expanded from Q8_0 at load,
// and the host token embedding); fast_weight_table_build checks every description and lays out the ABI records.  The
// DLL deep-copies names and descriptors at bind time and keeps the payload pointers; the engine keeps the payloads
// until ~Engine (and, without a drain proof, until the process ends).
//
// A BF16-from-Q8_0 tensor is lent only when the engine checked, at the expansion, that every block's FP16 scale d was
// finite (DevW provenance): the DLL's own Q8_0 -> BF16 rounding equals the engine's for finite d, and the original
// bytes are gone after the expansion, so that check cannot be made later.  An unverified one turns WEIGHTS off; the
// engine's own load and run are unaffected.
//
// Before the bind every lent tensor is matched to its origin (fast_weight_manifest_check): the manifest row the loaded
// model read it from and the row of the pack the DLL is bound to (EngineOptions::fast_prefill.pack_dir may name
// another pack than the model's) - same tensor, shard, offset and bytes - and the two packs' metadata digests are the
// same.  Any difference turns WEIGHTS off with its reason (pack_mismatch, shard_mismatch, offset_mismatch,
// tensor_mismatch) and bind is never called.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "strata/glm/fast_prefill_types.hpp"

namespace strata::glm {

// GGUF type numbers the trunk, head and embedding use.
inline constexpr uint32_t kFastGgmlF32 = 0, kFastGgmlF16 = 1, kFastGgmlQ8_0 = 8, kFastGgmlQ4_K = 12,
                          kFastGgmlQ5_K = 13, kFastGgmlQ6_K = 14, kFastGgmlBF16 = 30;

/// Bytes of one row of ne0 elements in a GGUF type, 0 for a type or a width this table does not know (a width past
/// UINT64_MAX / 4 elements is refused for every type, so no product here overflows).
inline uint64_t fast_ggml_row_bytes(uint32_t type, uint64_t ne0) noexcept {
    if (ne0 > UINT64_MAX / 4) return 0;                   // the largest factor below is 4
    switch (type) {
    case kFastGgmlF32: return ne0 * 4;
    case kFastGgmlF16: return ne0 * 2;
    case kFastGgmlBF16: return ne0 * 2;
    case kFastGgmlQ8_0: return ne0 % 32 ? 0 : ne0 / 32 * 34;
    case kFastGgmlQ4_K: return ne0 % 256 ? 0 : ne0 / 256 * 144;
    case kFastGgmlQ5_K: return ne0 % 256 ? 0 : ne0 / 256 * 176;
    case kFastGgmlQ6_K: return ne0 % 256 ? 0 : ne0 / 256 * 210;
    default: return 0;
    }
}

/// What the engine knows about one tensor it lends.
struct FastWeightSource {
    std::string name;                     ///< the exact GGUF tensor name
    uint32_t ggml_type = 0;               ///< the GGUF type (8 for a BF16-from-Q8_0 tensor)
    uint32_t storage = 0;                 ///< kFastWeightStorage*
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t bytes = 0;                   ///< the payload as held (BF16 bytes for storage 2)
    uint64_t alloc_bytes = 0;             ///< the allocation (device) or vector size (host) the payload lives in
    const void* data = nullptr;
    bool bf16_from_q8_verified = false;   ///< storage 2 only: every block's scale was finite at the expansion
};

/// The table and the memory its records point into (keep it alive while the DLL may read the descriptors).
struct FastWeightTableHolder {
    FastWeightTableHolder() = default;
    FastWeightTableHolder(const FastWeightTableHolder&) = delete;            // the records point into names / views
    FastWeightTableHolder& operator=(const FastWeightTableHolder&) = delete;
    FastWeightTable33 table{};
    std::vector<FastWeightView33> views;
    std::vector<std::string> names;
    void clear() { table = FastWeightTable33{}; views.clear(); names.clear(); }
};

/// The host embedding's size rule: rows * row_bytes(type, 4096), type Q6_K or Q4_K (the engine's embedding read).
inline bool fast_embd_host_size_ok(uint32_t type, uint64_t rows, uint64_t host_bytes) noexcept {
    if (type != kFastGgmlQ6_K && type != kFastGgmlQ4_K) return false;
    const uint64_t rb = fast_ggml_row_bytes(type, 4096);
    return rows > 0 && rb > 0 && rows <= UINT64_MAX / rb && rows * rb == host_bytes;
}

namespace fast_weight_detail {
inline bool mul_ok(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}
}  // namespace fast_weight_detail

/// Checks every source and lays out the ABI table.  false + why (a short token) refuses the whole table: WEIGHTS off.
///   * 1..2048 sources; names 1..127 bytes, no NUL, unique;
///   * storage 1: a known GGUF type, bytes == rows * row_bytes(type, ne0);
///   * storage 2: ggml_type Q8_0, provenance verified, bytes == elements * 2 (BF16), row_bytes = ne0 * 2;
///   * storage 3: at most one (none is accepted; the engine's own table always has it), Q6_K / Q4_K,
///     ne0 4096, bytes == ne1 * row_bytes (the host embedding rule);
///   * every payload non-null, bytes <= alloc_bytes, no product overflow.
inline bool fast_weight_table_build_unchecked(const std::vector<FastWeightSource>& src, uint32_t device,
                                              uint64_t generation,
                                              const std::array<std::array<uint8_t, 32>, 3>& metadata_sha256,
                                              FastWeightTableHolder& out, std::string& why) {
    using fast_weight_detail::mul_ok;
    out.clear();
    if (src.empty() || src.size() > kFastWeightViewsMax) { why = "weights_count"; return false; }
    if (generation == 0) { why = "weights_generation"; return false; }
    std::set<std::string> seen;
    int host_embeds = 0;
    out.names.reserve(src.size());
    out.views.reserve(src.size());
    for (const FastWeightSource& s : src) {
        if (s.name.empty() || s.name.size() > kFastWeightNameMax || s.name.find('\0') != std::string::npos) {
            why = "weights_name";
            return false;
        }
        if (!seen.insert(s.name).second) { why = "weights_duplicate"; return false; }
        if (!s.data) { why = "weights_missing"; return false; }
        uint64_t rows = 1;
        if (!mul_ok(s.ne[1], s.ne[2], rows) || !mul_ok(rows, s.ne[3], rows) || s.ne[0] == 0 || rows == 0) {
            why = "weights_shape";
            return false;
        }
        uint64_t row_bytes = 0, want = 0;
        switch (s.storage) {
        case kFastWeightStorageDevice:
            row_bytes = fast_ggml_row_bytes(s.ggml_type, s.ne[0]);
            if (!row_bytes) { why = "weights_type"; return false; }
            break;
        case kFastWeightStorageBf16FromQ8:
            if (s.ggml_type != kFastGgmlQ8_0) { why = "weights_type"; return false; }
            if (!s.bf16_from_q8_verified) { why = "provenance_unverified"; return false; }
            if (s.ne[0] % 32 || !mul_ok(s.ne[0], 2, row_bytes)) { why = "weights_shape"; return false; }
            break;
        case kFastWeightStorageHostEmbed:
            if (++host_embeds > 1) { why = "weights_embed"; return false; }
            if (s.ne[0] != 4096 || s.ne[2] != 1 || s.ne[3] != 1 || !fast_embd_host_size_ok(s.ggml_type, s.ne[1], s.bytes)) {
                why = "weights_embed";
                return false;
            }
            row_bytes = fast_ggml_row_bytes(s.ggml_type, s.ne[0]);
            break;
        default: why = "weights_storage"; return false;
        }
        if (!mul_ok(rows, row_bytes, want) || want != s.bytes) { why = "weights_bytes"; return false; }
        if (s.bytes > s.alloc_bytes) { why = "weights_range"; return false; }
        const uintptr_t base = reinterpret_cast<uintptr_t>(s.data);
        if (s.bytes > UINTPTR_MAX - base) { why = "weights_range"; return false; }
        out.names.push_back(s.name);
        FastWeightView33 v{};
        v.name_bytes = uint32_t(s.name.size());
        v.ggml_type = s.ggml_type;
        v.storage = s.storage;
        v.flags = 0;
        for (int d = 0; d < 4; ++d) v.ne[d] = s.ne[d];
        v.row_bytes = row_bytes;
        v.bytes = s.bytes;
        v.name = nullptr;                                 // set below, once names stops growing
        v.data = s.data;
        out.views.push_back(v);
    }
    for (size_t i = 0; i < out.views.size(); ++i) out.views[i].name = out.names[i].data();
    out.table.size = uint32_t(sizeof(FastWeightTable33));
    out.table.version = kFastWeightTableVersion;
    out.table.count = uint32_t(out.views.size());
    out.table.device = device;
    out.table.generation = generation;
    for (int k = 0; k < 3; ++k) std::memcpy(out.table.metadata_sha256[k], metadata_sha256[size_t(k)].data(), 32);
    out.table.entries = out.views.data();
    why.clear();
    return true;
}

/// The table builder's entry: on a refusal `out` is left empty (no partial table).
inline bool fast_weight_table_build(const std::vector<FastWeightSource>& src, uint32_t device, uint64_t generation,
                                    const std::array<std::array<uint8_t, 32>, 3>& metadata_sha256,
                                    FastWeightTableHolder& out, std::string& why) {
    if (fast_weight_table_build_unchecked(src, device, generation, metadata_sha256, out, why)) return true;
    out.clear();
    return false;
}

/// One lent tensor against the manifest row the loaded model read it from (loaded) and the row of the pack the DLL is
/// bound to (pack).  Both rows must name the same tensor - type, shape, shard (index, file name and path), offset and
/// bytes - and the engine's view must be of that row: the same type and shape, and the row's bytes as held (storage
/// 1 and 3) or as the Q8_0 bytes the BF16 was expanded from (storage 2).  A pack whose layout, types and sizes match but
/// whose rows point at another shard or offset is refused: the DLL would treat other bytes as the ones it borrowed.
/// false + why: tensor_mismatch (absent, type, shape or bytes), shard_mismatch, offset_mismatch.
inline bool fast_weight_origin_check(const FastWeightSource& s, const FastTensorOrigin& loaded, const FastTensorOrigin& pack,
                                     std::string& why) {
    using fast_weight_detail::mul_ok;
    if (!loaded.found || !pack.found) { why = "tensor_mismatch"; return false; }
    if (loaded.ggml_type != pack.ggml_type || loaded.bytes != pack.bytes) { why = "tensor_mismatch"; return false; }
    for (int d = 0; d < 4; ++d)
        if (loaded.ne[d] != pack.ne[d]) { why = "tensor_mismatch"; return false; }
    if (loaded.shard != pack.shard || loaded.shard < 0 || loaded.shard_name != pack.shard_name ||
        loaded.shard_path != pack.shard_path) {
        why = "shard_mismatch";
        return false;
    }
    if (loaded.offset != pack.offset) { why = "offset_mismatch"; return false; }
    if (s.ggml_type != loaded.ggml_type) { why = "tensor_mismatch"; return false; }
    for (int d = 0; d < 4; ++d)
        if (s.ne[d] != loaded.ne[d]) { why = "tensor_mismatch"; return false; }
    uint64_t original = s.bytes;                  // the bytes the engine's copy came from
    if (s.storage == kFastWeightStorageBf16FromQ8) {
        uint64_t n = 1;
        for (int d = 0; d < 4; ++d)
            if (!mul_ok(n, s.ne[d], n)) { why = "tensor_mismatch"; return false; }
        if (n % 32 || !mul_ok(n / 32, 34, original)) { why = "tensor_mismatch"; return false; }
    }
    if (original != loaded.bytes) { why = "tensor_mismatch"; return false; }
    return true;
}

/// Every source through fast_weight_origin_check.  Loaded / Pack: FastTensorOrigin(const std::string& name).
template <class Loaded, class Pack>
bool fast_weight_manifest_check(const std::vector<FastWeightSource>& srcs, Loaded&& loaded, Pack&& pack, std::string& why) {
    for (const FastWeightSource& s : srcs)
        if (!fast_weight_origin_check(s, loaded(s.name), pack(s.name), why)) return false;
    return true;
}

/// The loaded model's pack and the pack the DLL is bound to: the same three metadata files (glm_model.json,
/// glm_tensors.tsv, glm_experts.tsv, raw SHA-256).  A different file means a different manifest: pack_mismatch.
inline bool fast_pack_digests_match(const std::array<std::array<uint8_t, 32>, 3>& loaded,
                                    const std::array<std::array<uint8_t, 32>, 3>& pack) noexcept {
    return loaded == pack;
}

/// 64 hex digits (either case) into a raw SHA-256.  false: anything else (out unchanged).
inline bool fast_sha256_from_hex(const std::string& hex, std::array<uint8_t, 32>& out) noexcept {
    if (hex.size() != 64) return false;
    auto nib = [](char c) -> int {
        return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
    };
    std::array<uint8_t, 32> r{};
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        r[i] = uint8_t(hi * 16 + lo);
    }
    out = r;
    return true;
}
/// The three hex digests (glm_model.json, glm_tensors.tsv, glm_experts.tsv) as FastPackDigests.  false: any is not one.
inline bool fast_pack_digests_from_hex(const std::string& model_json, const std::string& tensors_tsv,
                                       const std::string& experts_tsv, FastPackDigests& out) noexcept {
    FastPackDigests d{};
    if (!fast_sha256_from_hex(model_json, d[0]) || !fast_sha256_from_hex(tensors_tsv, d[1]) ||
        !fast_sha256_from_hex(experts_tsv, d[2]))
        return false;
    out = d;
    return true;
}

/// One lent tensor's row in the planner's table (the T row of every program it writes) against the row the loaded
/// model read it from: the same type, shape, shard file name and path, offset and bytes (the table has no shard index).
/// false + why = planner_mismatch.
inline bool fast_weight_planner_row_check(const FastTensorOrigin& loaded, const FastTensorOrigin& planner,
                                          std::string& why) {
    bool same = loaded.found && planner.found && loaded.ggml_type == planner.ggml_type &&
                loaded.shard_name == planner.shard_name && loaded.shard_path == planner.shard_path &&
                loaded.offset == planner.offset && loaded.bytes == planner.bytes;
    for (int d = 0; same && d < 4; ++d) same = loaded.ne[d] == planner.ne[d];
    if (!same) why = "planner_mismatch";
    return same;
}

/// WEIGHTS provenance, before bind is called.  Three sides must agree:
///   loaded   the model as loaded - the digests of the metadata bytes it parsed (nullptr: not known) and its rows;
///   planner  the planner that writes every program's T rows - the digests and rows of its open (nullptr digests:
///            it shows none);
///   pack     the pack the DLL is bound to, as it is now - its digests read now and its manifest's rows.
/// Checked in this order: planner_unproven (no planner digests), pack_metadata (no load-time digests),
/// planner_mismatch (the planner opened other metadata than the model loaded), pack_mismatch (the bound pack's
/// metadata now is not what the model loaded: another pack, or the files replaced after the load), then every lent
/// tensor through fast_weight_origin_check (loaded against pack: tensor / shard / offset_mismatch) and
/// fast_weight_planner_row_check (loaded against planner: planner_mismatch).  Rows: FastTensorOrigin(const std::string&).
template <class Loaded, class Planner, class Pack>
bool fast_weight_provenance_check(const std::vector<FastWeightSource>& srcs, const FastPackDigests* loaded_digests,
                                  Loaded&& loaded, const FastPackDigests* planner_digests, Planner&& planner,
                                  const FastPackDigests& pack_digests, Pack&& pack, std::string& why) {
    if (!planner_digests) { why = "planner_unproven"; return false; }
    if (!loaded_digests) { why = "pack_metadata"; return false; }
    if (!fast_pack_digests_match(*loaded_digests, *planner_digests)) { why = "planner_mismatch"; return false; }
    if (!fast_pack_digests_match(*loaded_digests, pack_digests)) { why = "pack_mismatch"; return false; }
    for (const FastWeightSource& s : srcs) {
        const FastTensorOrigin l = loaded(s.name);
        if (!fast_weight_origin_check(s, l, pack(s.name), why)) return false;
        if (!fast_weight_planner_row_check(l, planner(s.name), why)) return false;
    }
    return true;
}

/// fast_v33_setup's WEIGHTS order: the provenance (Origins: bool(FastPackDigests& digests_out, std::string& why)), the
/// table over those digests (Build: bool(const FastPackDigests&, std::string& why)), and only then the DLL's bind
/// (Bind: bool(std::string& why)).  A failed step stops there: bind is never called on a table that was not proven.
template <class Origins, class Build, class Bind>
bool fast_weights_bind_proven(Origins&& origins, Build&& build, Bind&& bind, std::string& why) {
    FastPackDigests d{};
    if (!origins(d, why)) return false;
    if (!build(static_cast<const FastPackDigests&>(d), why)) return false;
    return bind(why);
}

/// Why WEIGHTS is not used for this open (a short token, printed on the open line), "" when it may be.  Checked in this
/// order: the DLL has no v3.3 / does not advertise WEIGHTS / lacks the bind export, NextN is not loaded (the L45 views
/// come from it; without it every layer stays on the DLL's file path), the request did not ask for it.
inline const char* fast_weights_unavailable_reason(bool has_v33, uint32_t advertised, bool bind_export, bool has_mtp,
                                                   uint32_t requested) noexcept {
    if (!has_v33) return "no_v33";
    if (!(advertised & kFastFeatWeights)) return "not_advertised";
    if (!bind_export) return "no_bind_export";
    if (!has_mtp) return "mtp_off";
    if (!(requested & kFastFeatWeights)) return "not_requested";
    return "";
}

/// SEIDAN_FASTPF_V33 (diagnostic opt-in): the v3.3 feature bits to request, decimal 0..7.  Unset / empty: 0.  Anything
/// else: -1 (the caller warns and requests nothing).
inline int parse_fast_v33_request(const char* v) noexcept {
    if (!v || !*v) return 0;
    int n = 0;
    for (const char* c = v; *c; ++c) {
        if (*c < '0' || *c > '9') return -1;
        n = n * 10 + (*c - '0');
        if (n > int(kFastFeatKnownMask)) return -1;
    }
    return n;
}
/// SEIDAN_FASTPF_V33_SLOTS: IQ ring slots 1..4.  Unset / empty: 1.  Anything else: -1.
inline int parse_fast_v33_slots(const char* v) noexcept {
    if (!v || !*v) return 1;
    if (v[1] != '\0' || v[0] < '1' || v[0] > '4') return -1;
    return v[0] - '0';
}

}  // namespace strata::glm
