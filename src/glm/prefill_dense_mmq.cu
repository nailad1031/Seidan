// llama.cpp MMQ (MIT), from the same checkout as the linked ggml.
#include "strata/glm/prefill_dense_mmq.hpp"
#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>

namespace strata::glm {
static_assert(MMQ_ITER_K == 256, "Review dense MMQ raw-weight K alignment after upstream changes");
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
size_t quant_bytes(int n, int64_t k) {
    const size_t padded = size_t((k + 511) / 512 * 512);
    if (size_t(n) > (std::numeric_limits<size_t>::max() / sizeof(block_q8_1_mmq) - 128) / (padded / 128))
        throw std::length_error("dense MMQ workspace overflow");
    // Upstream tile loads can read padding after the last logical column (A1 contract).
    return (size_t(n) * (padded / 128) + 128) * sizeof(block_q8_1_mmq);
}
}
PrefillDenseMmq::PrefillDenseMmq() {
    int device = 0;
    check(cudaGetDevice(&device));
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, device));
    if (!supports_cc(p.major, p.minor)) throw std::runtime_error("dense MMQ requires sm_120");
    ctx_ = new ggml_backend_cuda_context(device);
}
PrefillDenseMmq::~PrefillDenseMmq() {
    // Engine drains its streams before destroying this adapter.
    if (quant_) cudaFree(quant_);
    delete static_cast<ggml_backend_cuda_context*>(ctx_);
}
void PrefillDenseMmq::run(int type, const void* weight, const float* input, float* output,
                        int64_t k, int64_t m, int n, void* stream) {
    // GLM53FLASH-87: Q5_K (the huihui Q2 file's non-expert matrices) through the same upstream MMQ
    if ((type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q5_K) || !supports_k(k) || m <= 0 || n <= 8 ||
        k % ggml_blck_size(ggml_type(type)))
        throw std::invalid_argument("dense MMQ invalid type/shape");
    const auto s = static_cast<cudaStream_t>(stream);
    const size_t needed = quant_bytes(n, k);
    if (needed > capacity_) {
        check(cudaStreamSynchronize(s));
        void* next = nullptr;
        check(cudaMalloc(&next, needed));
        if (quant_) {
            const auto e = cudaFree(quant_);
            if (e != cudaSuccess) { cudaFree(next); check(e); }
        }
        quant_ = next;
        capacity_ = needed;
        std::fprintf(stderr, "glm dense MMQ: workspace_bytes=%zu K=%lld T=%d\n", capacity_, (long long)k, n);
    }
    const auto t = ggml_type(type);
    quantize_mmq_q8_1_cuda(input, nullptr, quant_, t, k, k, int64_t(n)*k, int64_t(n)*k,
                          (k+511)/512*512, n, 1, 1, s);
    check(cudaGetLastError());
    const mmq_args a = {static_cast<const char*>(weight), t, static_cast<const int*>(quant_),
        nullptr, nullptr, output, nullptr, k, m, n, k/ggml_blck_size(t), n, m,
        1, 1, 0, 0, 0, 1, 1, 0, 0, 0, n, n};
    auto& ctx = *static_cast<ggml_backend_cuda_context*>(ctx_);
    if (t == GGML_TYPE_Q6_K) mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, a, s);
    else if (t == GGML_TYPE_Q5_K) mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, a, s);
    else mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, s);
    check(cudaGetLastError());
}
}
