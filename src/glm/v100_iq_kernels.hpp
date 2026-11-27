#pragma once
#include "strata/kernels/iq_kernels.hpp"
// Separate symbols are essential when the primary sm_120 library is linked too.
namespace strata::v100_kernels {
using strata::kernels::NativeExpertLayout;
size_t iq_row_bytes(int t, int64_t n) noexcept;
void quantize_q8_1_rows(const float*, int64_t, int64_t, void*, void*);
NativeExpertLayout native_expert_layout(int, int, int64_t, int64_t);
size_t native_expert_scratch_bytes(int64_t, int64_t);
void native_expert_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*,
                           const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t,
                           const void*, void*, float*, void*);
// The same for decode jobs with exact counts and at most four entries per group (v100_expert_rows.cuh): false if the
// formats / sizes are not handled (then native_expert_grouped).
bool native_expert_rows(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*,
                        const int32_t*, const int32_t*, int64_t groups, int64_t entries, int max_group, const void*,
                        void*, float*, void*);
// GLMNEXT-26 W234 Part 2 (opt-in STRATA_GLM_V100_GRAPH): the formats native_expert_rows handles, and its variant for a
// captured graph (count and clamp read from the device, grids for `cap` entries; v100_expert_rows.cuh)
bool native_expert_rows_supported(const NativeExpertLayout&) noexcept;
bool native_expert_rows_graph(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*,
                              const int32_t*, const int32_t*, const int32_t* n_entries, const float* clamp, int cap,
                              int max_group, const void*, void*, float*, void*);
}
