#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::glm {
// Prompt-only adapter for raw GGUF Q6_K/Q8_0 rows (and Q5_K, GLM53FLASH-87). Owns reusable packed activations.
class PrefillDenseMmq {
public:
    // Raw weight rows have no K padding; the upstream Q6_K/Q8_0 VRAM tile reads 256 elements.
    static constexpr bool supports_k(int64_t k) noexcept { return k > 0 && k % 256 == 0; }
    PrefillDenseMmq();
    ~PrefillDenseMmq();
    PrefillDenseMmq(const PrefillDenseMmq&) = delete;
    PrefillDenseMmq& operator=(const PrefillDenseMmq&) = delete;
    void run(int type, const void* weight, const float* input, float* output,
             int64_t k, int64_t m, int n, void* stream);
private:
    void* ctx_ = nullptr;
    void* quant_ = nullptr;
    size_t capacity_ = 0;
};
}
