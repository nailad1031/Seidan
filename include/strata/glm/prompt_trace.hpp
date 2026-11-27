// Optional host ranges for Nsight Systems; no CUDA events/synchronization are added.
#pragma once
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define STRATA_GLM_HAS_NVTX 1
#else
#define STRATA_GLM_HAS_NVTX 0
#endif
namespace strata::glm {
struct PromptTrace {
    bool active=false;
    PromptTrace(bool enabled,const char* name) {
#if STRATA_GLM_HAS_NVTX
        if(enabled){nvtxRangePushA(name);active=true;}
#else
        (void)enabled;(void)name;
#endif
    }
    ~PromptTrace(){
#if STRATA_GLM_HAS_NVTX
        if(active)nvtxRangePop();
#endif
    }
    PromptTrace(const PromptTrace&)=delete;
    PromptTrace& operator=(const PromptTrace&)=delete;
};
}
