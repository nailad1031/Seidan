// include/strata/glm/kv_quant.hpp - opt-in quantization of the MLA latent cache (DsaCache::latent), host + device.
//
// --kv-cache-quant fp16|q8|q4 (env SEIDAN_KV_CACHE_QUANT / STRATA_GLM_KV_CACHE_QUANT; default fp16).  Only the
// 512-wide latent rows are quantized; the indexer key / gate / pooled rows stay F16 (small, and the DSA top-k
// selection depends on them).  fp16 (mode 0) is the legacy layout: 1024 bytes per position, the legacy kernels,
// bitwise-unchanged output.
//
// Row layouts (one row per cached position, rows contiguous, row stride = row_bytes(mode)):
//   fp16  [0, 1024)   512 x F16                                                  1024 B/row
//   q8    [0, 512)    512 x int8 q,  group g = elements 32g .. 32g+31           544 B/row (53.1% of fp16)
//         [512, 544)  16 x F16 d_g   (symmetric: d = f16(amax / 127), q = clamp(rint(x / d), -127, 127), x' = q * d)
//   q4    [0, 256)    256 bytes, byte b = element 2b (low nibble) | element 2b+1 (high nibble), group g = bytes 16g..16g+15
//         [256, 288)  16 x F16 d_g   (symmetric, ggml Q4_0 style: m = the group's signed value of largest magnitude,
//                                    d = f16(m / -8), n = clamp(rint(x / d) + 8, 0, 15), x' = (n - 8) * d)  288 B/row (28.1%)
// Both quantized strides are multiples of 32 bytes (544 = 17 x 32, 288 = 9 x 32), so the elastic cache's 256-byte
// aligned context segments (block / floor-step starts of 4096 / 65536 positions) stay aligned, and the attention
// kernels' 4-byte (q8) / 2-byte (q4) per-thread loads are naturally aligned.
//
// The same scalar code is the host reference (strata-glm-kv-quant-test) and the device quantizer: division and
// rounding are IEEE round-to-nearest-even on both sides (__fdiv_rn / __float2int_rn / __float2half_rn on the device
// even under -use_fast_math), so host and device produce the same bytes for the same F32 input.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define STRATA_KVQ_HD __host__ __device__
#else
#define STRATA_KVQ_HD
#endif

namespace strata::glm::kvq {

inline constexpr int kWidth = 512;      // == kLatent
inline constexpr int kGroup = 32;
inline constexpr int kGroups = kWidth / kGroup;   // 16
inline constexpr int kFp16 = 0, kQ8 = 1, kQ4 = 2;

STRATA_KVQ_HD constexpr int64_t row_bytes(int mode) {
    return mode == kQ8 ? kWidth + kGroups * 2 : mode == kQ4 ? kWidth / 2 + kGroups * 2 : int64_t(kWidth) * 2;
}
STRATA_KVQ_HD constexpr int scale_offset(int mode) { return mode == kQ8 ? kWidth : kWidth / 2; }
static_assert(row_bytes(kFp16) == 1024 && row_bytes(kQ8) == 544 && row_bytes(kQ4) == 288, "kv quant row layout");
static_assert(row_bytes(kQ8) % 32 == 0 && row_bytes(kQ4) % 32 == 0, "kv quant rows must stay 32-byte multiples");

inline bool valid_mode(int mode) { return mode == kFp16 || mode == kQ8 || mode == kQ4; }
inline const char* name(int mode) { return mode == kQ8 ? "q8" : mode == kQ4 ? "q4" : "fp16"; }
/// "fp16" | "q8" | "q4" (exact, lower case).  false: not one of them (the caller refuses to start).
inline bool parse(const char* s, int& mode) {
    if (!s) return false;
    if (std::strcmp(s, "fp16") == 0) { mode = kFp16; return true; }
    if (std::strcmp(s, "q8") == 0) { mode = kQ8; return true; }
    if (std::strcmp(s, "q4") == 0) { mode = kQ4; return true; }
    return false;
}
/// Engine::open's rule: the option when the caller set it explicitly, else the env value (STRATA_GLM_KV_CACHE_QUANT
/// through getenv_prefixed: SEIDAN_ / SPARSION_ / STRATA_GLM_), else the option (default 0).  A set, non-empty env
/// value that is not fp16|q8|q4 refuses even when the option is explicit (as the other opt-in env switches do).
inline bool resolve(int opt_mode, bool opt_explicit, const char* env, int& mode, std::string& err) {
    mode = opt_mode;
    if (env && *env) {
        int env_mode = kFp16;
        if (!parse(env, env_mode)) { err = "STRATA_GLM_KV_CACHE_QUANT must be fp16, q8 or q4"; return false; }
        if (!opt_explicit) mode = env_mode;
    }
    if (!valid_mode(mode)) { err = "kv_cache_quant must be 0 (fp16), 1 (q8) or 2 (q4)"; return false; }
    return true;
}

/// Latent bytes of `layers` MLA caches of `positions` rows (the trunk's 11 + NextN's 1 = 12 in production).
inline uint64_t latent_bytes(int mode, int64_t positions, int layers) {
    return uint64_t(positions) * uint64_t(row_bytes(mode)) * uint64_t(layers);
}
inline uint64_t saved_bytes(int mode, int64_t positions, int layers) {
    return latent_bytes(kFp16, positions, layers) - latent_bytes(mode, positions, layers);
}

// ---- the native latent rows of a RAM prefix image (prefix_image.hpp) --------------------
/// meta latent_format of a native PrefixImage latent (rows of row_bytes(mode) bytes exactly as stored on the device:
/// group 32, the 16 F16 scales after the codes at scale_offset(mode)).  "" for fp16 (an F16 image has no latent_format).
/// A change to the row layout above must change this string (v2): an older image is then refused, never misread.
inline const char* latent_format(int mode) { return mode == kQ8 || mode == kQ4 ? "kvq-g32-f16scale-v1" : ""; }
/// One stored q8 / q4 row is well formed: its 16 F16 scales are finite (no Inf / NaN exponent) and, for q8, no code
/// in [0, 512) is 0x80 (-128: q8_code clamps to [-127, 127], so a -128 never comes from the quantizer).  Every q4
/// nibble is a valid code and a negative scale is what q4_scale produces for a positive extreme, so q4 checks only the
/// scales.  false for fp16 / an unknown mode (only native rows are checked here).
inline bool row_valid(const uint8_t* row, int mode) {
    if (mode != kQ8 && mode != kQ4) return false;
    const uint8_t* sc = row + scale_offset(mode);
    for (int g = 0; g < kGroups; ++g) {
        uint16_t h;
        std::memcpy(&h, sc + 2 * g, 2);
        if ((h & 0x7C00u) == 0x7C00u) return false;
    }
    return mode != kQ8 || std::memchr(row, 0x80, size_t(kWidth)) == nullptr;
}

// ---- elastic cache (W14 / Build 7a elastic_fine) context-segment math with the row stride -----------------------
/// Bytes of the context segment [begin, ...) of `seg_bytes` that must stay with the cache so rows < pos_need are
/// usable: 0 if pos_need <= begin; the whole segment when the rest is below one expert blob (min_blob); else the
/// prefix up to pos_need.  row = row_bytes(mode); for fp16 it is the legacy (pos_need - begin) * kLatent * 2.
inline uint64_t el_fine_floor(int64_t begin, uint64_t seg_bytes, int64_t pos_need, uint64_t row, uint64_t min_blob) {
    if (pos_need <= begin) return 0;
    const uint64_t off = uint64_t(pos_need - begin) * row;
    if (off >= seg_bytes || seg_bytes - off < min_blob) return seg_bytes;
    return off;
}
/// The first position not covered by a floor of `floor_bytes` in a segment starting at `begin`.
inline int64_t el_floor_pos(int64_t begin, uint64_t floor_bytes, uint64_t row) { return begin + int64_t(floor_bytes / row); }
/// Bytes of the elastic_fine context segment of one latent cache (positions kElFineStep .. context).
inline uint64_t el_fine_segment_bytes(int64_t context, int64_t step, uint64_t row) {
    return context > step ? uint64_t(context - step) * row : 0;
}

// ---- F16 <-> F32 (host: IEEE round-to-nearest-even, subnormals kept; device: the CUDA intrinsics) ----------------
STRATA_KVQ_HD inline float half_to_float(uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {                                          // subnormal: normalize
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            bits = sign | (uint32_t(127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (man << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
#endif
}
STRATA_KVQ_HD inline uint16_t float_to_half(float f) {
#ifdef __CUDA_ARCH__
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return uint16_t(sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u : 0));   // Inf / NaN
    if (ax >= 0x477FF000u) return uint16_t(sign | 0x7C00u);                // rounds to >= 65520: Inf
    if (ax < 0x38800000u) {                                                 // below 2^-14: F16 subnormal or 0
        if (ax < 0x33000000u) return sign;                                  // < 2^-25: rounds to 0 (2^-25 ties to 0)
        const uint32_t e = ax >> 23, m = (ax & 0x7FFFFFu) | 0x800000u;
        // value = m * 2^(e-150); F16 subnormal unit 2^-24: q = m * 2^(e-126) = m >> (126 - e), 14 <= 126 - e <= 24
        const int drop = 126 - int(e);
        const uint32_t q = m >> drop, rem = m & ((1u << drop) - 1u), half = 1u << (drop - 1);
        const uint32_t r = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
        return uint16_t(sign | r);
    }
    // normal: rebias the exponent, round the 13 dropped mantissa bits to nearest even (a carry may bump the exponent)
    const uint32_t v = ax - ((127u - 15u) << 23);
    const uint32_t q = v >> 13, rem = v & 0x1FFFu;
    const uint32_t r = q + ((rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ? 1u : 0u);
    return uint16_t(sign | r);
#endif
}

STRATA_KVQ_HD inline float div_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
STRATA_KVQ_HD inline float mul_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
STRATA_KVQ_HD inline int rint_i(float x) {
#ifdef __CUDA_ARCH__
    return __float2int_rn(x);
#else
    return int(std::nearbyint(x));                     // default rounding mode: nearest, ties to even
#endif
}

// ---- per-group scalar rules (shared by the host reference and the device warp quantizer) -------------------------
/// q8: the group's F16 scale from max |x|.
STRATA_KVQ_HD inline uint16_t q8_scale(float amax) { return float_to_half(div_rn(amax, 127.0f)); }
STRATA_KVQ_HD inline int q8_code(float x, float d) {
    if (d == 0.0f) return 0;
    const int q = rint_i(div_rn(x, d));
    return q < -127 ? -127 : q > 127 ? 127 : q;
}
/// q4: the group's F16 scale from its signed extreme m (largest magnitude; the negative one wins only if strictly larger).
STRATA_KVQ_HD inline float q4_extreme(float mx, float mn) { return -mn > mx ? mn : mx; }
STRATA_KVQ_HD inline uint16_t q4_scale(float m) { return float_to_half(div_rn(m, -8.0f)); }
STRATA_KVQ_HD inline int q4_code(float x, float d) {     // 0 .. 15 (value n - 8)
    if (d == 0.0f) return 8;
    const int n = rint_i(div_rn(x, d)) + 8;
    return n < 0 ? 0 : n > 15 ? 15 : n;
}
STRATA_KVQ_HD inline float q8_value(int8_t q, float d) { return mul_rn(float(q), d); }
STRATA_KVQ_HD inline float q4_value(int n, float d) { return mul_rn(float(n - 8), d); }

// ---- whole rows (host reference; the device kernels in dsa.cu compute the same bytes per warp) ------------------
inline void quantize_row(const float* x, uint8_t* row, int mode) {
    if (mode == kFp16) {
        for (int j = 0; j < kWidth; ++j) { const uint16_t h = float_to_half(x[j]); std::memcpy(row + 2 * j, &h, 2); }
        return;
    }
    for (int g = 0; g < kGroups; ++g) {
        const float* xg = x + g * kGroup;
        float mx = xg[0], mn = xg[0], amax = std::fabs(xg[0]);
        for (int i = 1; i < kGroup; ++i) {
            mx = std::fmax(mx, xg[i]); mn = std::fmin(mn, xg[i]); amax = std::fmax(amax, std::fabs(xg[i]));
        }
        const uint16_t dh = mode == kQ8 ? q8_scale(amax) : q4_scale(q4_extreme(mx, mn));
        std::memcpy(row + scale_offset(mode) + 2 * g, &dh, 2);
        const float d = half_to_float(dh);
        if (mode == kQ8) {
            for (int i = 0; i < kGroup; ++i) row[g * kGroup + i] = uint8_t(int8_t(q8_code(xg[i], d)));
        } else {
            for (int i = 0; i < kGroup; i += 2)
                row[g * (kGroup / 2) + i / 2] = uint8_t(q4_code(xg[i], d) | (q4_code(xg[i + 1], d) << 4));
        }
    }
}
inline float row_scale(const uint8_t* row, int mode, int g) {
    uint16_t dh;
    std::memcpy(&dh, row + scale_offset(mode) + 2 * g, 2);
    return half_to_float(dh);
}
inline float dequant(const uint8_t* row, int mode, int j) {
    if (mode == kFp16) { uint16_t h; std::memcpy(&h, row + 2 * j, 2); return half_to_float(h); }
    const float d = row_scale(row, mode, j / kGroup);
    if (mode == kQ8) return q8_value(int8_t(row[j]), d);
    const uint8_t b = row[j >> 1];
    return q4_value((j & 1) ? (b >> 4) : (b & 15), d);
}
inline void dequant_row(const uint8_t* row, int mode, float* out) {
    for (int j = 0; j < kWidth; ++j) out[j] = dequant(row, mode, j);
}
/// export_prefix's F16 image row from a stored row (what the device export kernel writes).
inline void dequant_row_f16(const uint8_t* row, int mode, uint16_t* out) {
    for (int j = 0; j < kWidth; ++j) out[j] = float_to_half(dequant(row, mode, j));
}

}  // namespace strata::glm::kvq

#undef STRATA_KVQ_HD
