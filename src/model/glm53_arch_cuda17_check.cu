// src/model/glm53_arch_cuda17_check.cu - compiles include/strata/glm/glm53_arch.hpp as CUDA C++17, host and device.
//
// Built only as its own object target (CMakeLists.txt, STRATA_ENABLE_CUDA OR STRATA_GLM_V100_TIER): no existing CUDA
// target compiles or links it.  It proves the header is valid for nvcc at the CUDA standard the GPU targets use and
// that its values are usable in device code as compile-time constants.
#include "strata/glm/glm53_arch.hpp"

namespace {

using strata::glm::Glm53Arch;

static_assert(Glm53Arch::kEmbd == 4096 && Glm53Arch::kExperts == 288 && Glm53Arch::kSelCap == 2051,
              "Glm53Arch under nvcc");

template <int N>
struct DeviceWidth {
    static constexpr int value = N;
};

__global__ void glm53_arch_cuda17_probe(int* out) {
    // array bounds and template arguments: the uses that need a constant expression in device code
    __shared__ int lanes[Glm53Arch::kHc];
    if (threadIdx.x < unsigned(Glm53Arch::kHc)) lanes[threadIdx.x] = DeviceWidth<Glm53Arch::kEmbd>::value;
    __syncthreads();
    if (threadIdx.x == 0) out[0] = lanes[0] + Glm53Arch::kExpertsUsed + Glm53Arch::kLatent;
}

} // namespace

// Referenced so the kernel is not discarded as unused; never launched.
using Glm53ArchProbeFn = void (*)(int*);
Glm53ArchProbeFn seidan_glm53_arch_cuda17_probe_address() { return &glm53_arch_cuda17_probe; }
