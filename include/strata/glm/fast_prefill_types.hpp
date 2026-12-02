// include/strata/glm/fast_prefill_types.hpp (opt-in, default OFF): the types the engine shares with the
// fast prefill DLL (prefix_native.dll) and with the program writer /
// emit converter (fast_prefill_plan.hpp, fast_prefill_convert.hpp, reached only through the two interfaces below).
// Host only: no CUDA headers, no Windows headers.
//
// The three structs mirror the DLL's borrowed-workspace ABI byte for byte; static_assert fixes their
// sizes (96 / 72 / 32 B) and the offsets the DLL reads.  The function pointer types mirror PrefixEmit,
// pi_open / pi_close / pi_error, and the v1/v2 borrowed run and serve-bound guard entry points.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "strata/glm/kv_quant.hpp"

namespace strata::glm {

struct PrefixImage;   // include/strata/glm/prefix_image.hpp
struct PrefixBufferPool;   // include/strata/glm/prefix_image.hpp (W239 build 5 Part 3)

// ---- DLL ABI (borrow.h kBorrowAbi 1) ----------------------------------------------------------------------------------
inline constexpr uint32_t kFastBorrowAbi = 1;
inline constexpr uint64_t kFastAlign = 256;                    // borrow.h kAlign: span base, arena, lent bytes
inline constexpr uint64_t kFastWorkspaceBytes = 32ull << 20;   // borrow.h kWorkspaceBytes: one LtPlan workspace
inline constexpr int kFastWorkspacesV1 = 24;                   // borrow.h kWorkspaces: DLL v1 wants exactly 24
inline constexpr int kFastViewLayers = 46;                     // the view's rows: trunk layers 0..44 and NextN 45
inline constexpr int kFastRouted = 288;                        // borrow.h kRouted
inline constexpr int kFastViewExperts = kFastViewLayers * kFastRouted;   // borrow.h kExperts (13,248)
inline constexpr int kFastFirstRouted = 3, kFastLastRouted = 44;         // borrow.h iq_plan: routed main layers 3..44
inline constexpr int kFastMaxTotal = 262144, kFastMaxPass = 65536;       // request.h kMaxTotal / kMaxPass

/// borrow.h LeaseExpert (= p2perf::Expert): one expert's host bytes [gate | up | down].  The DLL reads host, mapped
/// (nullptr: pageable, copied through the staging cell), bytes, ty and off (borrow_iq.inc); remote / K / M stay 0.
struct LeaseExpert {
    const uint8_t* host; const uint8_t* mapped; const uint8_t* remote; uint64_t bytes;
    int ty[3], K[3], M[3]; uint64_t off[3];
};
static_assert(sizeof(LeaseExpert) == 96, "borrow.h LeaseExpert is 96 B");
static_assert(offsetof(LeaseExpert, mapped) == 8 && offsetof(LeaseExpert, bytes) == 24 &&
              offsetof(LeaseExpert, ty) == 32 && offsetof(LeaseExpert, off) == 72, "borrow.h LeaseExpert offsets");

/// borrow.h PrefixBorrow: the lent span [base, base + bytes) of the engine's expert cache, the host view, the staging
/// cell, the STOP cell and the physical reserve the DLL checks before it starts (entry_borrowed.inc:43-45).
struct PrefixBorrow {
    uint32_t abi, expert_count;
    uint64_t epoch;
    uint8_t* base; uint64_t bytes;
    const LeaseExpert* experts;
    uint8_t* staging; uint64_t staging_bytes;
    volatile uint32_t* stop;
    uint64_t physical_reserve;
};
static_assert(sizeof(PrefixBorrow) == 72, "borrow.h PrefixBorrow is 72 B (native_adapter.PrefixBorrow ctypes)");
static_assert(offsetof(PrefixBorrow, epoch) == 8 && offsetof(PrefixBorrow, base) == 16 &&
              offsetof(PrefixBorrow, bytes) == 24 && offsetof(PrefixBorrow, experts) == 32 &&
              offsetof(PrefixBorrow, staging) == 40 && offsetof(PrefixBorrow, staging_bytes) == 48 &&
              offsetof(PrefixBorrow, stop) == 56 && offsetof(PrefixBorrow, physical_reserve) == 64,
              "borrow.h PrefixBorrow offsets");

/// borrow.h PrefixCompletion (= P2LeaseCompletion): what the DLL fills after every borrowed call, whatever happened.
/// The drain proof is join_complete == 1 with join_recorded == epoch (entry_borrowed.inc:52-55).
struct PrefixCompletion { uint64_t epoch, join_recorded; uint32_t join_complete, worker_alive, cuda_error, stopped; };
static_assert(sizeof(PrefixCompletion) == 32, "borrow.h PrefixCompletion is 32 B");
static_assert(offsetof(PrefixCompletion, join_complete) == 16 && offsetof(PrefixCompletion, stopped) == 28,
              "borrow.h PrefixCompletion offsets");

/// native.h:8-9: the emit kinds and element types (offsets and counts are elements).
enum FastEmitKind : int {
    kFastEmitHidden = 1, kFastEmitResidual = 2, kFastEmitMatrix = 3, kFastEmitHistory = 4, kFastEmitLatent = 5,
    kFastEmitRawKey = 6, kFastEmitRawGate = 7, kFastEmitPool = 8, kFastEmitHead = 10,
};
enum FastEmitType : int { kFastTypeF32 = 0, kFastTypeBF16 = 1, kFastTypeF16 = 3 };

// ---- DLL entry points ---------------------------------------------------------------------------------------------------
using FastEmitFn = int (*)(void* user, int kind, int layer, int type, uint64_t offset, const void* data, uint64_t count);
using FastPiOpenFn = void* (*)();
using FastPiCloseFn = void (*)(void* handle);
using FastPiErrorFn = const char* (*)();   // pi::error is thread_local (bridge.cuh:17): read it on the calling thread
using FastRunBorrowedFn = int (*)(void* handle, const char* program, const char* pack, const int32_t* tokens, int total,
                                  const int* passes, int count, const char* report, FastEmitFn emit, void* user,
                                  const PrefixBorrow* borrow, PrefixCompletion* done);
using FastLeaseGuardV1Fn = int (*)(const char* permit, const char* owner, const char* token, int64_t deadline_unix);
using FastLeaseGuardV2Fn = int (*)(const char* owner, int64_t deadline_unix);

inline constexpr const char* kFastSymPiOpen = "pi_open";
inline constexpr const char* kFastSymPiClose = "pi_close";
inline constexpr const char* kFastSymPiError = "pi_error";
inline constexpr const char* kFastSymRunV1 = "p2_prefix_run_borrowed_v1";
inline constexpr const char* kFastSymGuardV1 = "p2_prefix_lease_guard_v1";
inline constexpr const char* kFastSymRunV2 = "p2_prefix_run_borrowed_v2";     // DLL v2 (C4), optional
inline constexpr const char* kFastSymGuardV2 = "p2_prefix_lease_guard_v2";    // DLL v2 (C4), optional

// ---- GLMNEXT-85 Option B1 (opt-in): the DLL's _img_v1 entry (prefix_from_prefill src/native.h, entry_img_v1.inc) ------
/// native.h PrefixImageRows, byte for byte: projector rows replacing the token embedding at absolute prompt positions
/// (before the 4 HC streams and the NextN cache read it).  positions strictly increasing in [0, total); rows
/// [count][width] of dtype; rows_bytes = count * width * (4 F32 | 2 BF16); reserved 0.
struct PrefixImageRows {
    uint32_t struct_size, magic, version, dtype, width, count, reserved0, reserved1;
    const int32_t* positions;
    const void* rows;
    uint64_t rows_bytes;
};
inline constexpr uint32_t kFastImageMagic = 0x31524950u;   // "PIR1" little endian
inline constexpr uint32_t kFastImageVersion = 1, kFastImageF32 = 0, kFastImageBF16 = 1, kFastImageWidth = 4096;
static_assert(sizeof(PrefixImageRows) == 56, "native.h PrefixImageRows is 56 B");
static_assert(offsetof(PrefixImageRows, count) == 20 && offsetof(PrefixImageRows, reserved1) == 28 &&
              offsetof(PrefixImageRows, positions) == 32 && offsetof(PrefixImageRows, rows) == 40 &&
              offsetof(PrefixImageRows, rows_bytes) == 48, "native.h PrefixImageRows offsets");
/// p2_prefix_run_borrowed_img_v1: v2's 12 arguments, then the rows (nullptr / count 0: the v2 call itself).
using FastRunBorrowedImgFn = int (*)(void* handle, const char* program, const char* pack, const int32_t* tokens, int total,
                                     const int* passes, int count, const char* report, FastEmitFn emit, void* user,
                                     const PrefixBorrow* borrow, PrefixCompletion* done, const PrefixImageRows* images);
inline constexpr const char* kFastSymRunImgV1 = "p2_prefix_run_borrowed_img_v1";   // GLMNEXT-85 B1, optional

// ---- Phase 2A/2B (Chunk-Streamed IQ C=16/C=8, opt-in): capability query export -----------------------------------------
using FastHasChunkIqFn = int (*)();
inline constexpr const char* kFastSymHasChunkIq = "p2_prefix_has_chunk_iq";       // optional (old DLL: absent -> 0)

// ---- R7.4 Phase 2C (kv_in_place, opt-in): mirror of DLL src/kv_in_place_api.h ------------------------------------------
struct PrefixKvLayer {
    int32_t layer;
    int32_t cap;
    uint16_t* latent;
    uint16_t* pooled;
};
static_assert(sizeof(PrefixKvLayer) == 24, "kv_in_place_api.h PrefixKvLayer is 24 B");
static_assert(offsetof(PrefixKvLayer, layer) == 0 && offsetof(PrefixKvLayer, cap) == 4 &&
              offsetof(PrefixKvLayer, latent) == 8 && offsetof(PrefixKvLayer, pooled) == 16,
              "kv_in_place_api.h PrefixKvLayer offsets");

struct PrefixKvInPlace {
    uint32_t struct_size;
    uint32_t version;
    uint32_t layer_count;
    uint32_t reserved;
    const PrefixKvLayer* layers;
};
static_assert(sizeof(PrefixKvInPlace) == 24, "kv_in_place_api.h PrefixKvInPlace is 24 B");
static_assert(offsetof(PrefixKvInPlace, struct_size) == 0 && offsetof(PrefixKvInPlace, version) == 4 &&
              offsetof(PrefixKvInPlace, layer_count) == 8 && offsetof(PrefixKvInPlace, reserved) == 12 &&
              offsetof(PrefixKvInPlace, layers) == 16,
              "kv_in_place_api.h PrefixKvInPlace offsets");

inline constexpr uint32_t kFastKvInPlaceVersion = 1;
inline constexpr uint32_t kFastKvInPlaceVersionV2 = 2;
inline constexpr uint32_t kFastKvInPlaceLayers = 12;

// Quantized kv_in_place capability bitmask returned by optional export p2_prefix_kv_in_place_caps().
// Contract for bit 1 (Q8) and bit 2 (Q4) -- never reuse these bits if any point changes; assign a new bit instead,
// and ignore unknown bits (bit >= 3) on the engine side:
//   1. Encoding: PrefixKvInPlace::version == 2, reserved == (quant & 0xFFu) | ((row_bytes & 0xFFFFu) << 8), top 8 bits == 0.
//   2. Row layout: matches kv_quant.hpp (544 B/row for Q8 with 16 F16 scales at offset 512;
//      288 B/row for Q4 with 16 F16 scales at offset 256).
//   3. Quantization input & math: input values are rounded to F16 first (half_round), then quantized with the
//      same Group-32 IEEE round-to-nearest-even rules as host kvq::quantize_row (kv_quant.hpp) and device
//      kvq_group<Q> (src/glm/dsa.cu; Q4 min uses -warp_max(-x)).
//   4. Pooled and raw key / gate buffers remain F16 in all modes.
//   5. Finiteness: the DLL detects NaN / Inf on the rounded latent values (not only on F16 scales) and fails the call.
inline constexpr uint32_t kFastKvCapFp16 = 1u << 0;       // 0x1: F16 (1024 B/row)
inline constexpr uint32_t kFastKvCapQ8   = 1u << 1;       // 0x2: Group-32 symmetric int8 + F16 scale (544 B/row)
inline constexpr uint32_t kFastKvCapQ4   = 1u << 2;       // 0x4: Group-32 symmetric nibble + F16 scale (288 B/row)
inline constexpr uint32_t kFastKvCapKnownMask = kFastKvCapFp16 | kFastKvCapQ8 | kFastKvCapQ4;

static_assert(kvq::row_bytes(kvq::kFp16) == 1024 && kvq::row_bytes(kvq::kQ8) == 544 && kvq::row_bytes(kvq::kQ4) == 288,
              "PrefixKvInPlace v2 row_bytes must match kv_quant.hpp (1024 / 544 / 288)");

using FastHasKvInPlaceFn = int (*)();
using FastKvInPlaceCapsFn = uint32_t (*)();
using FastRunBorrowedV3Fn = int (*)(void* handle, const char* program, const char* pack, const int32_t* tokens, int total,
                                    const int* passes, int count, const char* report, FastEmitFn emit, void* user,
                                    const PrefixBorrow* borrow, PrefixCompletion* done, const PrefixKvInPlace* kv_in_place);
using FastRunBorrowedImgV2Fn = int (*)(void* handle, const char* program, const char* pack, const int32_t* tokens, int total,
                                       const int* passes, int count, const char* report, FastEmitFn emit, void* user,
                                       const PrefixBorrow* borrow, PrefixCompletion* done, const PrefixImageRows* images,
                                       const PrefixKvInPlace* kv_in_place);
inline constexpr const char* kFastSymHasKvInPlace = "p2_prefix_has_kv_in_place";
inline constexpr const char* kFastSymKvInPlaceCaps = "p2_prefix_kv_in_place_caps";
inline constexpr const char* kFastSymRunV3 = "p2_prefix_run_borrowed_v3";
inline constexpr const char* kFastSymRunImgV2 = "p2_prefix_run_borrowed_img_v2";

/// Packs quantized kv_in_place v2 reserved field: (quant & 0xFF) | ((row_bytes & 0xFFFF) << 8), top 8 bits 0.
/// Only Q8 (1) and Q4 (2) are encoded in v2; fp16 (0) always uses v1 (reserved=0) and returns 0 here.
inline constexpr uint32_t fast_kv_in_place_pack_v2(int kvq_mode) noexcept {
    if (kvq_mode != kvq::kQ8 && kvq_mode != kvq::kQ4) return 0u;
    const uint32_t q = static_cast<uint32_t>(kvq_mode) & 0xFFu;
    const uint32_t rb = static_cast<uint32_t>(kvq::row_bytes(kvq_mode)) & 0xFFFFu;
    return q | (rb << 8);
}
static_assert(fast_kv_in_place_pack_v2(kvq::kQ8) == 0x00022001u, "Q8 v2 packed reserved == 1 | (544 << 8)");
static_assert(fast_kv_in_place_pack_v2(kvq::kQ4) == 0x00012002u, "Q4 v2 packed reserved == 2 | (288 << 8)");
static_assert(fast_kv_in_place_pack_v2(kvq::kFp16) == 0u, "v2 must never pack quant=0 (fp16 uses v1)");

/// Unpacks and validates a v2 PrefixKvInPlace::reserved value (accepts only Q8/544 and Q4/288 with top 8 bits == 0).
inline constexpr bool fast_kv_in_place_unpack_v2(uint32_t reserved, int& quant_out, uint32_t& row_bytes_out) noexcept {
    if ((reserved >> 24) != 0u) return false;
    const int q = static_cast<int>(reserved & 0xFFu);
    const uint32_t rb = (reserved >> 8) & 0xFFFFu;
    if ((q == kvq::kQ8 && rb == static_cast<uint32_t>(kvq::row_bytes(kvq::kQ8))) ||
        (q == kvq::kQ4 && rb == static_cast<uint32_t>(kvq::row_bytes(kvq::kQ4)))) {
        quant_out = q;
        row_bytes_out = rb;
        return true;
    }
    return false;
}

/// Pure builder for the 24-byte PrefixKvInPlace argument passed to the DLL:
/// - kvq_mode == 0 (fp16): version=1, reserved=0 (byte-identical to v1; v2 never sends quant=0).
/// - kvq_mode == 1 (q8) / 2 (q4): version=2, reserved=(quant | (row_bytes << 8)), top 8 bits 0.
/// - Any other mode: returns zero-initialized struct (struct_size == 0, fail-closed).
inline PrefixKvInPlace fast_make_kv_in_place_arg(int kvq_mode, const PrefixKvLayer* layers) noexcept {
    PrefixKvInPlace a{};
    if (kvq_mode == kvq::kFp16) {
        a.struct_size = uint32_t(sizeof(PrefixKvInPlace));
        a.version = kFastKvInPlaceVersion;
        a.layer_count = kFastKvInPlaceLayers;
        a.reserved = 0u;
        a.layers = layers;
    } else if (kvq_mode == kvq::kQ8 || kvq_mode == kvq::kQ4) {
        a.struct_size = uint32_t(sizeof(PrefixKvInPlace));
        a.version = kFastKvInPlaceVersionV2;
        a.layer_count = kFastKvInPlaceLayers;
        a.reserved = fast_kv_in_place_pack_v2(kvq_mode);
        a.layers = layers;
    }
    return a;
}

/// Guard check for import_prefix: armed_quant is -1 unless armed by an in-flight fast_prefill call with the exact
/// kvq_mode (0/1/2) sent to the DLL; accepts only when armed and matching engine_kvq_mode.
inline constexpr bool fast_kv_in_place_import_quant_matches(int armed_quant, int engine_kvq_mode) noexcept {
    return (armed_quant == kvq::kFp16 || armed_quant == kvq::kQ8 || armed_quant == kvq::kQ4) &&
           armed_quant == engine_kvq_mode;
}

/// The 3-way check import_prefix runs on a kv_in_place image: the mode armed by the in-flight fast prefill call (the
/// mode it sent to the DLL), the mode the sink wrote into the image (meta kv_in_place_quant) and the engine's
/// kv_cache_quant must be one and the same of 0 / 1 / 2.  image_tag == nullptr: the image has no such key, accepted
/// only for fp16 (armed and engine both 0), the format such images had before the tag existed.  A key that is present
/// must hold one digit: present but empty is refused for every mode (PrefixImage::find_meta tells the two apart).
inline bool fast_kv_in_place_import_three_way(int armed_quant, const std::string* image_tag, int engine_kvq_mode) noexcept {
    if (!fast_kv_in_place_import_quant_matches(armed_quant, engine_kvq_mode)) return false;
    if (!image_tag) return armed_quant == kvq::kFp16;
    if (image_tag->size() != 1 || (*image_tag)[0] < '0' || (*image_tag)[0] > '2') return false;
    return int((*image_tag)[0] - '0') == armed_quant;
}
inline constexpr const char* kFastKvInPlaceQuantMeta = "kv_in_place_quant";

/// The inputs of Engine::Impl::fast_kv_in_place_active, as values (the engine fills them; the host test sets them).
struct FastKvInPlaceGate {
    bool fast_on = false;
    int api = 1, faces = 2, workspaces = kFastWorkspacesV1;
    bool dll_kv_in_place = false;          ///< FastPrefillApi::has_kv_in_place()
    bool has_mtp = false;                  ///< NextN loaded (the 12th MLA layer)
    bool env_enabled = false;              ///< SEIDAN_FASTPF_KV_IN_PLACE=1
    bool has_sink = false;                 ///< FastPrefillOptions::make_sink_kv_in_place set
    int kvq_mode = 0;                      ///< the engine's kv_cache_quant
    bool dll_supports_quant = false;       ///< FastPrefillApi::supports_kv_in_place_quant(kvq_mode)
    bool policy_allows_quant = false;      ///< kv_in_place_quant_policy_allows(open-time policy, kvq_mode)
};
/// kv_in_place is active when every common condition holds; then fp16 needs nothing more (caps and policy never gate
/// it) and q8 / q4 need both the DLL's caps bit and the open-time policy.
inline bool fast_kv_in_place_active_eval(const FastKvInPlaceGate& g) noexcept {
    if (!(g.fast_on && g.api == 2 && g.faces == 1 && g.workspaces == 1 && g.dll_kv_in_place && g.has_mtp &&
          g.env_enabled && g.has_sink))
        return false;
    if (g.kvq_mode == kvq::kFp16) return true;
    if (g.kvq_mode != kvq::kQ8 && g.kvq_mode != kvq::kQ4) return false;
    return g.dll_supports_quant && g.policy_allows_quant;
}

// ---- prefix DLL v3.3 (opt-in, default OFF): weight borrowing, LtPlan reuse, IQ staging through the engine ------------
// The DLL reports major.minor.features through p2_prefix_get_abi_v33 ([63:48] major, [47:32] minor, [31:0] features).
// The engine accepts major == 3 && minor >= 3 and ignores unknown feature bits; any other major or minor < 3 means
// "no v3.3" (every new feature off, the v3.2 entries as before).  The kv_in_place quant caps stay with
// p2_prefix_kv_in_place_caps.  Records are naturally aligned; sizes and offsets are fixed below.
inline constexpr uint32_t kFastAbiV33Major = 3, kFastAbiV33MinMinor = 3;
inline constexpr uint32_t kFastFeatLtCache = 1u << 0;     ///< LtPlan descriptors / algorithms reused across calls
inline constexpr uint32_t kFastFeatWeights = 1u << 1;     ///< the engine's resident weights borrowed (bind_weights)
inline constexpr uint32_t kFastFeatIqRing = 1u << 2;      ///< pageable experts staged through the engine's CopyPool
inline constexpr uint32_t kFastFeatKnownMask = kFastFeatLtCache | kFastFeatWeights | kFastFeatIqRing;

inline constexpr uint32_t kFastWeightStorageDevice = 1;      ///< GGUF bytes as uploaded, on the engine's device
inline constexpr uint32_t kFastWeightStorageBf16FromQ8 = 2;  ///< a Q8_0 tensor the engine expanded to BF16 at load
inline constexpr uint32_t kFastWeightStorageHostEmbed = 3;   ///< the host token embedding (embd_host)
inline constexpr uint32_t kFastWeightTableVersion = 1, kFastIqStageVersion = 1, kFastRunOptionsVersion = 1;
inline constexpr uint32_t kFastWeightViewsMax = 2048, kFastWeightNameMax = 127;
inline constexpr uint32_t kFastIqStageMaxSlots = 4;

/// One tensor the engine lends: the exact GGUF name (name_bytes bytes, no NUL inside), the GGUF type (still Q8_0 = 8
/// for storage 2), every ne[] (1s included), the row stride and the payload bytes, and where the payload is.
struct FastWeightView33 {
    uint32_t name_bytes, ggml_type, storage, flags;
    uint64_t ne[4], row_bytes, bytes;
    const char* name;
    const void* data;
};
static_assert(sizeof(FastWeightView33) == 80, "FastWeightView33 is 80 B");
static_assert(offsetof(FastWeightView33, storage) == 8 && offsetof(FastWeightView33, ne) == 16 &&
              offsetof(FastWeightView33, row_bytes) == 48 && offsetof(FastWeightView33, bytes) == 56 &&
              offsetof(FastWeightView33, name) == 64 && offsetof(FastWeightView33, data) == 72,
              "FastWeightView33 offsets");

/// The table bind_weights_v33 deep-copies (names and descriptors; the payloads stay the engine's).  metadata_sha256:
/// the raw SHA-256 of the pack's glm_model.json, glm_tensors.tsv and glm_experts.tsv, in that order.
struct FastWeightTable33 {
    uint32_t size, version, count, device;
    uint64_t generation;
    uint8_t metadata_sha256[3][32];
    const FastWeightView33* entries;
};
static_assert(sizeof(FastWeightTable33) == 128, "FastWeightTable33 is 128 B");
static_assert(offsetof(FastWeightTable33, generation) == 16 && offsetof(FastWeightTable33, metadata_sha256) == 24 &&
              offsetof(FastWeightTable33, entries) == 120, "FastWeightTable33 offsets");

/// One pinned host slot of the IQ staging ring.
struct FastStageSlot33 {
    void* host;
    uint64_t bytes;
};
static_assert(sizeof(FastStageSlot33) == 16 && offsetof(FastStageSlot33, bytes) == 8, "FastStageSlot33 is 16 B");

/// The DLL's CPU fill of a pageable expert into a slot: synchronous, 0 = copied.  Called one at a time from a thread
/// the DLL owns (not always the same OS thread); the engine guards it with a token, never with a thread id.
using FastCopyFn33 = int (*)(void* user, void* dst, const void* src, uint64_t bytes);
/// slot_count 1 (the dedicated staging cell) or 2..4 (plus unused engine stage cells).  copy == nullptr: memcpy.
struct FastIqStage33 {
    uint32_t size, version, slot_count, reserved;
    const FastStageSlot33* slots;
    void* user;
    FastCopyFn33 copy;
};
static_assert(sizeof(FastIqStage33) == 40, "FastIqStage33 is 40 B");
static_assert(offsetof(FastIqStage33, slots) == 16 && offsetof(FastIqStage33, user) == 24 &&
              offsetof(FastIqStage33, copy) == 32, "FastIqStage33 offsets");

/// run_borrowed_v33's options: flags = the requested feature bits (unknown bits and reserved != 0 are refused);
/// weight_generation only with WEIGHTS, stage only with IQ_RING; images null = text, kv null = the arena path.
struct FastRunOptions33 {
    uint32_t size, version, flags, reserved;
    uint64_t weight_generation;
    const PrefixImageRows* images;
    const PrefixKvInPlace* kv;
    const FastIqStage33* stage;
};
static_assert(sizeof(FastRunOptions33) == 48, "FastRunOptions33 is 48 B");
static_assert(offsetof(FastRunOptions33, weight_generation) == 16 && offsetof(FastRunOptions33, images) == 24 &&
              offsetof(FastRunOptions33, kv) == 32 && offsetof(FastRunOptions33, stage) == 40,
              "FastRunOptions33 offsets");

using FastGetAbiV33Fn = uint64_t (*)();
using FastBindWeightsV33Fn = int (*)(void* handle, const char* pack, const FastWeightTable33* table);
using FastRunBorrowedV33Fn = int (*)(void* handle, const char* program, const char* pack, const int32_t* tokens,
                                     int32_t total, const int32_t* passes, int32_t count, const char* report,
                                     FastEmitFn emit, void* user, const PrefixBorrow* borrow, PrefixCompletion* done,
                                     const FastRunOptions33* options);
inline constexpr const char* kFastSymGetAbiV33 = "p2_prefix_get_abi_v33";
inline constexpr const char* kFastSymBindWeightsV33 = "p2_prefix_bind_weights_v33";
inline constexpr const char* kFastSymRunV33 = "p2_prefix_run_borrowed_v33";

struct FastAbiV33 {
    uint32_t major = 0, minor = 0, features = 0;
};
inline constexpr FastAbiV33 fast_abi_v33_decode(uint64_t v) noexcept {
    return FastAbiV33{uint32_t((v >> 48) & 0xFFFFu), uint32_t((v >> 32) & 0xFFFFu), uint32_t(v & 0xFFFFFFFFu)};
}
inline constexpr uint64_t fast_abi_v33_encode(uint32_t major, uint32_t minor, uint32_t features) noexcept {
    return (uint64_t(major & 0xFFFFu) << 48) | (uint64_t(minor & 0xFFFFu) << 32) | uint64_t(features);
}
inline constexpr bool fast_abi_v33_accepts(uint64_t v) noexcept {
    return fast_abi_v33_decode(v).major == kFastAbiV33Major && fast_abi_v33_decode(v).minor >= kFastAbiV33MinMinor;
}
/// The features the engine may use: accepted version, known bits only.
inline constexpr uint32_t fast_abi_v33_features(uint64_t v) noexcept {
    return fast_abi_v33_accepts(v) ? (fast_abi_v33_decode(v).features & kFastFeatKnownMask) : 0u;
}
static_assert(fast_abi_v33_accepts(fast_abi_v33_encode(3, 3, 0)) && fast_abi_v33_accepts(fast_abi_v33_encode(3, 7, 0)) &&
              !fast_abi_v33_accepts(fast_abi_v33_encode(3, 2, 7)) && !fast_abi_v33_accepts(fast_abi_v33_encode(4, 3, 7)),
              "v3.3 version rule: major 3, minor >= 3");

inline FastRunOptions33 fast_make_run_options33(uint32_t flags, uint64_t weight_generation, const PrefixImageRows* images,
                                                const PrefixKvInPlace* kv, const FastIqStage33* stage) noexcept {
    FastRunOptions33 o{};
    o.size = uint32_t(sizeof(FastRunOptions33));
    o.version = kFastRunOptionsVersion;
    o.flags = flags;
    o.weight_generation = (flags & kFastFeatWeights) ? weight_generation : 0;
    o.images = images;
    o.kv = kv;
    o.stage = (flags & kFastFeatIqRing) ? stage : nullptr;
    return o;
}
/// The engine-side copy of the DLL's argument rules (the engine checks what it sends; the DLL checks again).
inline bool fast_run_options33_check(const FastRunOptions33& o, const char*& why) noexcept {
    why = "";
    if (o.size != sizeof(FastRunOptions33) || o.version != kFastRunOptionsVersion || o.reserved != 0) { why = "options_header"; return false; }
    if (o.flags & ~kFastFeatKnownMask) { why = "options_flags"; return false; }
    if (((o.flags & kFastFeatWeights) != 0) != (o.weight_generation != 0)) { why = "options_generation"; return false; }
    if (((o.flags & kFastFeatIqRing) != 0) != (o.stage != nullptr)) { why = "options_stage"; return false; }
    return true;
}

/// The DLL's function table.  v1's five are required; v2's two are optional (api 2 requires both); img_v1, chunk_iq, and
/// kv_in_place (v3 / img_v2 / caps) are optional and never required (absent: old DLL behavior unchanged).
struct FastPrefillApi {
    void* module = nullptr;
    FastPiOpenFn pi_open = nullptr;
    FastPiCloseFn pi_close = nullptr;
    FastPiErrorFn pi_error = nullptr;
    FastRunBorrowedFn run_borrowed_v1 = nullptr;
    FastLeaseGuardV1Fn lease_guard_v1 = nullptr;
    FastRunBorrowedFn run_borrowed_v2 = nullptr;
    FastLeaseGuardV2Fn lease_guard_v2 = nullptr;
    FastRunBorrowedImgFn run_borrowed_img_v1 = nullptr;   // GLMNEXT-85 B1 (optional)
    FastHasChunkIqFn has_chunk_iq_fn = nullptr;           // Phase 2A/2B (optional)
    bool chunk_iq = false;                                // probed at load: has_v2() && has_chunk_iq_fn() == 1
    FastRunBorrowedV3Fn run_borrowed_v3 = nullptr;        // R7.4 Phase 2C (optional)
    FastRunBorrowedImgV2Fn run_borrowed_img_v2 = nullptr; // R7.4 Phase 2C (optional)
    FastHasKvInPlaceFn has_kv_in_place_fn = nullptr;      // R7.4 Phase 2C (optional)
    bool kv_in_place = false;                             // probed at load: has_v2() && v3 && img_v2 && has_kv_in_place_fn() == 1
    FastKvInPlaceCapsFn kv_in_place_caps_fn = nullptr;    // optional (absent on legacy DLLs)
    bool has_kv_in_place_caps_export = false;             // true iff p2_prefix_kv_in_place_caps symbol was resolved
    uint32_t kv_in_place_caps = 0;                        // probed bitmask when has_kv_in_place() && caps export present, else 0
    FastGetAbiV33Fn get_abi_v33 = nullptr;                // v3.3 (optional): version and feature word
    FastBindWeightsV33Fn bind_weights_v33 = nullptr;      // v3.3 (optional): WEIGHTS only
    FastRunBorrowedV33Fn run_borrowed_v33 = nullptr;      // v3.3 (optional)
    uint64_t abi_v33 = 0;                                 // get_abi_v33() when both it and the run resolved, else 0
    uint32_t v33_features = 0;                            // accepted version: its known feature bits, else 0
    bool has_v1() const noexcept { return pi_open && pi_close && pi_error && run_borrowed_v1 && lease_guard_v1; }
    bool has_v2() const noexcept { return run_borrowed_v2 && lease_guard_v2; }
    bool has_img_v1() const noexcept { return run_borrowed_img_v1 != nullptr && has_v2(); }
    bool has_chunk_iq() const noexcept { return chunk_iq && has_v2(); }
    bool has_kv_in_place() const noexcept { return kv_in_place && has_v2() && run_borrowed_v3 != nullptr && run_borrowed_img_v2 != nullptr; }
    /// v3.3: get_abi and the run resolved, version accepted, on top of the v2 pair.
    bool has_v33() const noexcept { return has_v2() && get_abi_v33 && run_borrowed_v33 && fast_abi_v33_accepts(abi_v33); }
    /// The v3.3 features the engine may request (WEIGHTS also needs the bind export).
    uint32_t v33_usable() const noexcept {
        if (!has_v33()) return 0u;
        uint32_t f = v33_features & kFastFeatKnownMask;
        if (!bind_weights_v33) f &= ~kFastFeatWeights;
        return f;
    }
    /// Returns true when the DLL supports kv_in_place for the requested kvq_mode (0=fp16, 1=q8, 2=q4).
    /// fp16 (mode 0) depends solely on has_kv_in_place() and never on caps; Q8/Q4 require the caps export and bit match.
    /// Unknown bits (bit >= 3) are ignored.
    bool supports_kv_in_place_quant(int mode) const noexcept {
        if (!has_kv_in_place()) return false;
        if (mode == kvq::kFp16) return true;
        if (mode == kvq::kQ8) return has_kv_in_place_caps_export && ((kv_in_place_caps & kFastKvCapQ8) != 0u);
        if (mode == kvq::kQ4) return has_kv_in_place_caps_export && ((kv_in_place_caps & kFastKvCapQ4) != 0u);
        return false;
    }
};

/// GLMNEXT-85 B1: the engine's pre-lend check of an image prompt's rows (Engine::fast_prefill_images, before the DLL
/// and before anything changes): at least one row, rows.size() == count * 4096, positions strictly increasing in
/// [0, n), every value finite.  false + why (a short token: images_empty / images_shape / images_order / images_range /
/// images_nonfinite).
inline bool fast_image_rows_check(const int32_t* positions, size_t count, const float* rows, size_t rows_len, int n,
                                  std::string& why) {
    if (!count || !positions || !rows) { why = "images_empty"; return false; }
    if (n < 1 || count > size_t(n) || rows_len / size_t(kFastImageWidth) != count || rows_len % size_t(kFastImageWidth)) {
        why = "images_shape"; return false;
    }
    int64_t prev = -1;
    for (size_t k = 0; k < count; ++k) {
        const int64_t p = positions[k];
        if (p <= prev) { why = "images_order"; return false; }
        if (p >= int64_t(n)) { why = "images_range"; return false; }
        prev = p;
    }
    for (size_t i = 0; i < rows_len; ++i) {
        const float v = rows[i];
        if (!std::isfinite(v)) { why = "images_nonfinite"; return false; }
    }
    return true;
}

/// GLMNEXT-85 B1: the PrefixImageRows of F32 rows (the caller's arrays stay alive for the DLL call).
inline PrefixImageRows fast_image_rows_f32(const int32_t* positions, size_t count, const float* rows) {
    PrefixImageRows m{};
    m.struct_size = uint32_t(sizeof(PrefixImageRows));
    m.magic = kFastImageMagic;
    m.version = kFastImageVersion;
    m.dtype = kFastImageF32;
    m.width = kFastImageWidth;
    m.count = uint32_t(count);
    m.positions = positions;
    m.rows = rows;
    m.rows_bytes = uint64_t(count) * kFastImageWidth * sizeof(float);
    return m;
}

// ---- C2's two interfaces --------------------------------------------------------------------------------------------
/// FastPrefillPlanner::plan's answer (prefill_integ/layout.py resident_passes / device_layout in C2's C++).
struct FastPrefillPassPlan {
    bool ok = false;
    int total = 0;                 ///< the prompt's tokens (the DLL's `total`)
    std::vector<int> passes;       ///< the DLL's `passes`: each 1..65,536, summing to total (request.h)
    uint64_t arena_bytes = 0;      ///< the program's A row: the Resident arena at the span's start (a 256 B multiple)
    uint64_t plan_bytes = 0;       ///< the program's A row: the LtPlan workspaces after it (v1 24 x 32 MiB, v2 32 MiB)
    int faces = 2;                 ///< IQ faces the program declares (2: iq0 + iq1, DLL v1; 1: no iq1 row, DLL v2)
    int iq_chunk = 0;              ///< 0: full 288-expert iq0; 16 or 8: chunk-streamed iq0 (Phase 2A/2B)
    bool kv_in_place = false;      ///< R7.4 Phase 2C: DLL writes F16 latent/pooled directly into engine KV buffers
    std::string tier;              ///< chosen layout tier ("" for legacy test doubles; "v2_default", "lowmem_v2_mid", ...)
    std::string reason;            ///< !ok: why (a short token)
};

/// Where a lent tensor's bytes came from: its manifest row (glm_tensors.tsv) and its shard (glm_model.json's list).
struct FastTensorOrigin {
    bool found = false;
    uint32_t ggml_type = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    int32_t shard = -1;                           ///< the shard's index in the pack's shard list (-1: not known)
    std::string shard_name, shard_path;           ///< its file name and its path (the engine normalizes it)
    uint64_t offset = 0, bytes = 0;               ///< the tensor's offset in that shard and its bytes there
};
/// A pack's three metadata digests (glm_model.json, glm_tensors.tsv, glm_experts.tsv; raw SHA-256).
using FastPackDigests = std::array<std::array<uint8_t, 32>, 3>;

/// C2's program writer.  plan() is pure; write_program() writes the per-request PI_PREFILL_MODEL_V2 file (model.tsv)
/// the DLL reads as its `program` argument (pi::Index).
class FastPrefillPlanner {
public:
    virtual ~FastPrefillPlanner() = default;
    /// The passes and the span a prompt of n tokens needs when at most lend_cap_bytes can be lent (segment 0's usable
    /// bytes at open).  ok = false when it does not fit.
    virtual FastPrefillPassPlan plan(int n, uint64_t lend_cap_bytes) const = 0;
    /// Capability-aware plan (Phase 1 / 2A / 2B): defaults to plan(n, lend_cap_bytes) for legacy planners / test doubles.
    virtual FastPrefillPassPlan plan_for(int n, uint64_t lend_cap_bytes, bool allow_chunk_iq, int max_passes) const {
        (void) allow_chunk_iq;
        (void) max_passes;
        return plan(n, lend_cap_bytes);
    }
    /// Capability-aware plan with R7.4 Phase 2C kv_in_place: defaults to 4-arg plan_for for legacy planners / test doubles.
    virtual FastPrefillPassPlan plan_for(int n, uint64_t lend_cap_bytes, bool allow_chunk_iq, int max_passes,
                                         bool allow_kv_in_place) const {
        (void) allow_kv_in_place;
        return plan_for(n, lend_cap_bytes, allow_chunk_iq, max_passes);
    }
    virtual bool write_program(const std::string& path, const FastPrefillPassPlan& plan, std::string& err) const = 0;
    /// prefix DLL v3.3 WEIGHTS: what this planner's programs are written from - the digests of the three metadata files
    /// as it read them at open (false: it cannot show them) and its row for a tensor (found = false: none).  The
    /// engine binds the weights only when these agree with the model as loaded; the defaults (test doubles, legacy
    /// planners) show nothing, so WEIGHTS stays off with them.
    virtual bool table_digests(FastPackDigests& out) const {
        (void) out;
        return false;
    }
    virtual FastTensorOrigin table_row(const std::string& name) const {
        (void) name;
        return FastTensorOrigin{};
    }
};

/// C2's emit converter (convert_glmnext.py in C++).  emit() runs on the DLL thread during the call; finish() on the
/// engine's thread after the DLL returned 0.  The image must pass prefix_image_check_layout and carry meta position = n
/// and tokens_sha256 = prefix_tokens_sha256(ids, n) (the engine checks both before import_prefix).
class FastPrefillSink {
public:
    virtual ~FastPrefillSink() = default;
    /// One chunk of the DLL's export (native.h PrefixEmit): 0 accepts it, anything else rejects it (the DLL stops).
    virtual int emit(int kind, int layer, int type, uint64_t offset, const void* data, uint64_t count) noexcept = 0;
    virtual bool finish(PrefixImage& image, std::string& err) = 0;
    /// W239 build 5 Part 3: true iff emit() checked the finiteness of every element finish() puts in the image (C2's
    /// EmitCollector does), so import may skip its second scan.  Default false (other sinks: the scan stays).
    virtual bool verified_finite() const noexcept { return false; }
    /// The kv_in_place quant mode the engine sent to the DLL for this request (0 / 1 / 2), before the DLL runs.  A sink
    /// that writes kv_in_place images records it as meta kv_in_place_quant; the default ignores it.
    virtual void set_kv_in_place_quant(int mode) noexcept { (void) mode; }
};

/// The PrefixEmit the engine passes to the DLL: user is the request's FastPrefillSink.
inline int fast_prefill_emit(void* user, int kind, int layer, int type, uint64_t offset, const void* data, uint64_t count) {
    return user ? static_cast<FastPrefillSink*>(user)->emit(kind, layer, type, offset, data, count) : 1;
}
static_assert(std::is_same<decltype(&fast_prefill_emit), FastEmitFn>::value, "fast_prefill_emit is a PrefixEmit");

/// One sink per request (the ids are the prompt's, valid until fast_prefill returns).
using FastPrefillSinkFactory = std::function<std::unique_ptr<FastPrefillSink>(const int32_t* ids, int n)>;
/// W239 build 5 Part 3 (STRATA_GLM_FAST_PREFILL_OPT bit 0): a sink whose image arrays come from the engine's pool (not
/// zeroed when uninit; every byte is written before finish succeeds) and go back to it when the sink gives up.
using FastPrefillPoolSinkFactory =
    std::function<std::unique_ptr<FastPrefillSink>(const int32_t* ids, int n, PrefixBufferPool* pool, bool uninit)>;

// W239 build 5 Part 3 environment values (serve options() and Engine::open; empty excluded by the callers):
// STRATA_GLM_FAST_PREFILL_OPT_MASK: decimal digits, 0..15 -> the value, else -1.
// STRATA_GLM_FAST_PREFILL_POOL_MAX_MB: decimal digits, 0..16777216 (0 = no limit) -> the value, else -1.
inline int parse_fast_opt_mask(const char* v) noexcept {
    if (!v || !*v) return -1;
    int n = 0;
    for (const char* c = v; *c; ++c) {
        if (*c < '0' || *c > '9') return -1;
        n = n * 10 + (*c - '0');
        if (n > 15) return -1;
    }
    return n;
}
inline int64_t parse_fast_pool_max_mb(const char* v) noexcept {
    if (!v || !*v) return -1;
    int64_t n = 0;
    for (const char* c = v; *c; ++c) {
        if (*c < '0' || *c > '9') return -1;
        n = n * 10 + (*c - '0');
        if (n > (int64_t(1) << 24)) return -1;
    }
    return n;
}
// bit 0: pooled host buffers, not zeroed; bit 1: no second finiteness scan of a verified image; bit 2: import_prefix's
// large arrays through the pinned staging ring; bit 3: fast_return's re-warm as async copies on xs.
inline constexpr int kFastOptPool = 1, kFastOptSkipFinite = 2, kFastOptStagedImport = 4, kFastOptAsyncWarm = 8;

// ---- engine options and reports -------------------------------------------------------------------------------------
/// EngineOptions::fast_prefill.  Default: every field at its default and dll_path empty = OFF (open loads, allocates,
/// starts and prints nothing for it).  Any other field set without dll_path refuses open (a mix-up, DESIGN sec.3.8).
struct FastPrefillOptions {
    std::string dll_path;                    ///< prefix_native.dll; empty = OFF
    std::string dll_sha256;                  ///< ON: the file's SHA-256 (64 hex); a mismatch never loads it
    int api = 1;                             ///< 1: p2_prefix_*_v1 (permit guard); 2: p2_prefix_*_v2 (DLL v2, C4)
    std::string permit;                      ///< api 1 only: the window's GPU-PERMIT-*.txt (the v1 guard checks it)
    std::string owner = "strata-glm-serve";  ///< api 2: the v2 guard's owner
    uint64_t physical_reserve = (1ull << 30) + (64ull << 20);   ///< free VRAM outside the span before a call (W134 A3)
    int faces = 2;                           ///< the program's IQ faces (C2): 2 (DLL v1) or 1 (DLL v2)
    int workspaces = kFastWorkspacesV1;      ///< the program's LtPlan workspaces (C2): 24 (DLL v1) or 1 (DLL v2)
    int64_t deadline_s = 1800;               ///< the guard's deadline = now + this, before pi_open and before every call
    std::string report_dir;                  ///< ON: per-request program (model.tsv) and DLL report files go here
    std::string pack_dir;                    ///< the DLL's pack argument; empty = the engine model's pack directory
    std::shared_ptr<const FastPrefillPlanner> planner;   ///< ON: C2's program writer
    FastPrefillSinkFactory make_sink;        ///< ON: C2's emit -> PrefixImage converter, one per request
    FastPrefillPoolSinkFactory make_sink_pooled;   ///< W239 Part 3 (optional): used only with STRATA_GLM_FAST_PREFILL_OPT bit 0
    FastPrefillSinkFactory make_sink_kv_in_place;  ///< R7.4 Phase 2C (optional): kv_in_place=true converter (fp16 KV + v3 DLL)
    FastPrefillPoolSinkFactory make_sink_kv_in_place_pooled; ///< R7.4 Phase 2C (optional): pooled kv_in_place=true converter
    bool optional = false;                   ///< GLMNEXT-83 WP2 (opt-in): soft-fail (auto-OFF) on unsupported env/GPU/driver
    int max_passes = 8;                      ///< Phase 1/2A/2B: pass budget for tiered layout selection (default 8)
};

/// One Engine::fast_prefill call.  route: "fast" (imported), "refused" (nothing changed: the caller may take
/// Engine::prefill), "failed" (the span was given back and the sequence reset: Engine::prefill may follow),
/// "cancelled" (*stop reached the DLL; err "cancelled"), "broken" (no drain proof: the engine refuses further use).
struct FastPrefillInfo {
    std::string route;
    int passes = 0;
    uint64_t lend_bytes = 0;
    uint64_t free_before = 0, free_after_open = 0;         ///< cudaMemGetInfo around pi_open at open (the DLL module)
    uint64_t free_before_call = 0, free_after_call = 0;   ///< around this call's DLL run (on the DLL thread)
    double dll_ms = 0, convert_ms = 0, import_ms = 0, warm_ms = 0;
    std::string reason;                                   ///< a short token ("" when imported)
    int warm_fix = 0;                                     ///< W157: STRATA_GLM_WARM_EVICT_FIX at open (1 = the fix ON)
    uint64_t warm_evicted = 0;                            ///< W157: entries this call's return warm evicted
    uint64_t mtp_stale = 0;                               ///< W157: stale NextN hits caught since open (insurance 1)
    int opt_mask = 0;                                     ///< W239 Part 3: STRATA_GLM_FAST_PREFILL_OPT(_MASK) at open (0 = OFF)
    double pool_mib = 0;                                  ///< W239 Part 3 (opt_mask bit 0): the pool's host MiB after this call
    std::string detail;                                   ///< GLMNEXT-83 WP2/WP3: closed-vocabulary failure detail token ("" when ok)
    int vision_full = 0;                                  ///< GLMNEXT-85 B1: 1 = Engine::fast_prefill_images (image rows)
    uint64_t image_rows = 0;                              ///< GLMNEXT-85 B1: the rows handed to the DLL's _img_v1 entry
    int iq_chunk = 0;                                     ///< Phase 2A/2B: 0 (full iq0), 16, or 8
    bool kv_in_place = false;                             ///< R7.4 Phase 2C: 1 when kv_in_place was used
    std::string tier;                                     ///< Phase 1/2A/2B: selected layout tier ("" when unset)
};

/// Engine::fast_prefill_plan: what fast_prefill would do for n tokens (for C3's rule function).
struct FastPrefillPlan {
    bool ok = false;
    uint64_t lend_cap = 0;         ///< segment 0's usable bytes at open: the most fast_lend cuts
    uint64_t need = 0;             ///< the span this prompt needs (arena + LtPlan workspaces, 256 B aligned)
    std::vector<int> passes;
    double est_s = 0;              ///< fast_prefill_estimate_s (fast_lend_plan.hpp)
    std::string reason;            ///< !ok: why
    int iq_chunk = 0;              ///< Phase 2A/2B: 0 (full iq0), 16, or 8
    bool kv_in_place = false;      ///< R7.4 Phase 2C: true when kv_in_place is active for this plan
    std::string tier;              ///< Phase 1/2A/2B: selected layout tier ("" when unset)
};

}  // namespace strata::glm
