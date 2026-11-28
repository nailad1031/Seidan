#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, sm_120 generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
// (plan v0.3 P3). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, Q2_0=42. Unsupported IDs throw in the byte-count
// and launch helpers; only the
// capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);

// sm_120 prefill GEMM (Q6_K=14 / Q8_0=8; also IQ3_S=21, IQ2_S=22,
// IQ4_XS=23 for individual expert matrices). Same unpadded Q8_1 and
// token-major FP32 output as MMVQ; 1 <= T <= 64*65535. No allocation/sync.
// T<64 or non-sm_120 dispatches to the original 8-column MMVQ using these
// already quantized rows.
struct NativeInt8TcEnv {
    bool disabled = false;       // true only when explicitly disabled (OFF direction only)
    const char* name = nullptr;  // matched environment variable name when disabled
};

// Pure parser for diagnostic disable switch (OFF direction only; ON values never force TC on).
inline bool native_int8_tc_env_forces_off(const char* value) noexcept {
    return value != nullptr && *value != '\0' && std::atoi(value) == 0;
}

// Single environment reader following SEIDAN_ > SPARSION_ > STRATA_GLM_ precedence.
inline NativeInt8TcEnv read_native_int8_tc_env() noexcept {
    static constexpr const char* kNames[] = {
        "SEIDAN_NATIVE_INT8_TC",
        "SPARSION_NATIVE_INT8_TC",
        "STRATA_GLM_NATIVE_INT8_TC",
    };
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    for (const char* name : kNames) {
        if (const char* v = std::getenv(name)) {
            const bool off = native_int8_tc_env_forces_off(v);
            return {off, off ? name : nullptr};
        }
    }
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    return {false, nullptr};
}

struct NativeInt8TcProbe {
    bool available = false;
    bool hardware_ok = false;
    bool image_ok = false;
    bool env_disabled = false;
    int device = -1;
    int cc_major = 0;
    int cc_minor = 0;
    int binary_version = 0;
    int ptx_version = 0;
    const char* reason = "unknown";
    const char* env_name = nullptr;
};

// Pure host admission resolver shared by dense and grouped native INT8 Tensor Core probes.
inline NativeInt8TcProbe resolve_native_int8_tc(int device, int cc_major, int cc_minor,
                                                bool attr_ok, int binary_version, int ptx_version,
                                                bool env_disabled, const char* env_name = nullptr) noexcept {
    NativeInt8TcProbe r;
    r.device = device;
    r.cc_major = cc_major;
    r.cc_minor = cc_minor;
    r.hardware_ok = cc_major >= 12;
    r.binary_version = attr_ok ? binary_version : 0;
    r.ptx_version = attr_ok ? ptx_version : 0;
    r.image_ok = r.hardware_ok && attr_ok && binary_version >= 120 && ptx_version >= 120;
    r.env_disabled = env_disabled;
    r.env_name = env_disabled ? env_name : nullptr;
    if (env_disabled) {
        r.available = false;
        r.reason = "env_off";
    } else if (!r.hardware_ok) {
        r.available = false;
        r.reason = "requires_sm_120";
    } else if (!r.image_ok) {
        r.available = false;
        r.reason = "image_unavailable";
    } else {
        r.available = true;
        r.reason = "enabled";
    }
    return r;
}

inline bool native_gemm_use_tensor_core(int64_t nt, bool tc_available) noexcept {
    return nt >= 64 && tc_available;
}

struct NativeMmvqChunk {
    int64_t col_offset = 0;
    int64_t q8_block_offset = 0;
    int64_t y_offset = 0;
    int ncols = 0;
};

inline NativeMmvqChunk native_gemm_mmvq_chunk(int64_t col_offset, int64_t n_in, int64_t n_out, int64_t nt) noexcept {
    return {col_offset, col_offset * (n_in / 32), col_offset * n_out, int(std::min<int64_t>(8, nt - col_offset))};
}

bool native_gemm_supported(int ggml_type) noexcept;
std::size_t native_gemm_q8_1_bytes(int64_t n_in, int64_t T);
void native_gemm_quantize_q8_1(const float* x, void* x_q8_1, int64_t n_in, int64_t T, void* stream);
NativeInt8TcProbe native_dense_tensor_core_probe(int device = -1);
void native_gemm_q8_1_dispatch(int type, const void* W, const void* x_q8_1, float* y,
                               int64_t n_in, int64_t n_out, int64_t T, void* stream,
                               bool allow_tensor_core);
void native_gemm_q8_1(int type, const void* W, const void* x_q8_1, float* y,
                     int64_t n_in, int64_t n_out, int64_t T, void* stream);

} // namespace strata::kernels
