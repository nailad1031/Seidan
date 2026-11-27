#pragma once
// GLMNEXT-87 cold start: the opt-in switches and the startup profile line (header only, no CUDA).
//
//   SEIDAN_COLD_OVERLAP=0|1 (SPARSION_ / STRATA_GLM_ fallbacks), default 0.  1: the arena's read, its pinning and the
//     V100 tier's upload overlap each other and Engine::open (serve.cpp); 0: the startup order of before, unchanged.
//   SEIDAN_V100_DOUBLE_STAGE=0|1, default = the overlap switch.  1: the V100 upload through two pinned staging blobs
//     (the host copy of blob k overlaps the DMA of blob k-1) and pinned arena blobs DMA'd directly.  Only with the
//     overlap (the OFF upload is V100Tier::open, untouched).
//
// Any other value throws std::invalid_argument (serve reports it and exits before any allocation).
#include "sparsion_env.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::glm::coldstart {

/// "0" / unset / empty -> 0, "1" -> 1, anything else -> -1.
inline int parse_01(const char* v) {
    if (!v || !*v) return 0;
    if (std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    return -1;
}

inline bool overlap_enabled() {
    const int v = parse_01(sparsion::getenv_prefixed("STRATA_GLM_COLD_OVERLAP"));
    if (v < 0) throw std::invalid_argument("SEIDAN_COLD_OVERLAP must be 0 or 1");
    return v == 1;
}

/// The two-blob staging: its own switch when set, else the overlap switch.
inline bool double_stage_enabled(bool overlap) {
    const char* raw = sparsion::getenv_prefixed("STRATA_GLM_V100_DOUBLE_STAGE");
    if (!raw || !*raw) return overlap;
    const int v = parse_01(raw);
    if (v < 0) throw std::invalid_argument("SEIDAN_V100_DOUBLE_STAGE must be 0 or 1");
    return v == 1;
}

/// Phase 0: the startup's stages in milliseconds (always measured; one stderr line before READY).
///   init: process start -> the arena's first allocation (CUDA contexts, V100 preflight, model, rank, the first
///         V100 count)          arena_read: the arena's read          pin_hot: its cudaHostRegister
///   v100_alloc / v100_load / v100_h2d: the tier's pool and buffers, its whole upload, the upload's DMA part
///   dense: Engine::open up to fill_cache (the 5090's non-routed tensors)   warm: the 5090's warm start
///   nextn: open_mtp   fast_open: the opt-in fast prefill   total: process start -> READY
struct StartupMs {
    double init = 0, arena_read = 0, pin_hot = 0, v100_alloc = 0, v100_load = 0, v100_h2d = 0;
    double dense = 0, warm = 0, nextn = 0, fast_open = 0, total = 0;
    bool overlap = false;
};

inline long long ms_round(double ms) { return ms <= 0 ? 0 : (long long) (ms + 0.5); }

inline std::string format_startup_ms(const StartupMs& s) {
    char b[512];
    std::snprintf(b, sizeof b,
                  "INFO startup_ms init=%lld arena_read=%lld pin_hot=%lld v100_alloc=%lld v100_load=%lld v100_h2d=%lld "
                  "dense=%lld warm=%lld nextn=%lld fast_open=%lld total=%lld overlap=%d",
                  ms_round(s.init), ms_round(s.arena_read), ms_round(s.pin_hot), ms_round(s.v100_alloc),
                  ms_round(s.v100_load), ms_round(s.v100_h2d), ms_round(s.dense), ms_round(s.warm), ms_round(s.nextn),
                  ms_round(s.fast_open), ms_round(s.total), s.overlap ? 1 : 0);
    return b;
}

}  // namespace strata::glm::coldstart
