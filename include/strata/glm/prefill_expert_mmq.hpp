#pragma once
#include "strata/kernels/iq_kernels.hpp"
#include <cstddef>

namespace strata::glm {
// Prompt only. 0: native q8 -> MMQ; 1: preserve native IQ2_S GU arithmetic.
class PrefillExpertMmq {
public:
    static bool supports(const kernels::NativeExpertLayout& l) noexcept;
    PrefillExpertMmq();
    ~PrefillExpertMmq();
    PrefillExpertMmq(const PrefillExpertMmq&) = delete;
    PrefillExpertMmq& operator=(const PrefillExpertMmq&) = delete;
    // Auto mode only: reserve the worst Stream-K fixup at open, without launching kernels.
    // An allocation refusal returns false so the engine can release its ring and retain G0.
    bool reserve_workspace(size_t& bytes);
    void run(const kernels::NativeExpertLayout& l, const unsigned long long* ptr,
             const int32_t* starts, int groups, const unsigned long long* dptr,
             const int32_t* dstart, const int32_t* dgroups, const int32_t* tok,
             const int32_t* dst, const void* xq, void* scratch, size_t scratch_bytes,
             float* out, int contract, void* stream);
private:
    void* ctx_ = nullptr;
};
}
