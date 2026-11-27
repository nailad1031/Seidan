// Reuse the exact primary GPU arithmetic, but emit only the GLM expert kernels,
// under separate symbols and with CUDA_ARCHITECTURES=70-real.
#define STRATA_GLM_V100_MINIMAL
#include "../kernels/cuda/iq_kernels.cu"
// the decode-sized experts with R rows per warp (bitwise the same results, faster on sm_70)
namespace strata::v100_kernels {
#include "v100_expert_rows.cuh"
}
