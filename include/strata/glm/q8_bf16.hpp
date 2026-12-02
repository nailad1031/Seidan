// include/strata/glm/q8_bf16.hpp - GLM53FLASH-87: Q8_0 -> BF16 for the control matrices the kernels read as BF16
// (strata::glm::q8_0_loads_as_bf16).  d * q is exact in f32 (an 11-bit FP16 significand times an 8-bit integer); the
// f32 -> BF16 step rounds to nearest even (Q8_0 of finite weights has no Inf/NaN).  Used by the engine at load and by
// the format test, so both run the same code.
#pragma once
#include "strata/artifact/dequant.hpp"

#include <cstdint>
#include <cstring>

namespace strata::glm {
inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
/// The FP16 scale d of one Q8_0 block is finite: its exponent bits are not all ones.
inline bool q8_0_block_scale_finite(const uint8_t* block) noexcept {
    uint16_t d;
    std::memcpy(&d, block, 2);
    return (d & 0x7C00u) != 0x7C00u;
}
/// n values (a multiple of 32) from n / 32 Q8_0 blocks of 34 bytes into dst.  Returns true when every block's FP16
/// scale d was finite, found in the same pass (the expansion reads each d anyway): a finite d maps to the same BF16 the
/// prefix DLL's own Q8_0 -> BF16 gives, and only a NaN / Inf d can make the two differ (the engine records the result
/// as the tensor's provenance; the bytes are gone after the expansion).
inline bool q8_0_to_bf16(const uint8_t* src, uint64_t n, uint16_t* dst) {
    float v[32];
    bool finite = true;
    for (uint64_t k = 0; k < n / 32; ++k) {
        finite = q8_0_block_scale_finite(src + k * 34) && finite;
        strata::dequantize_q8_0(src + k * 34, v);
        for (int j = 0; j < 32; ++j) dst[k * 32 + (uint64_t) j] = f32_to_bf16_rne(v[j]);
    }
    return finite;
}
/// The same rule as a scan of its own (the host test's reference for the result q8_0_to_bf16 returns).
inline bool q8_0_scales_finite(const uint8_t* src, uint64_t n) noexcept {
    for (uint64_t k = 0; k < n / 32; ++k)
        if (!q8_0_block_scale_finite(src + k * 34)) return false;
    return true;
}
}  // namespace strata::glm
