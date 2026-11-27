#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::glm {

struct MtpExperts {
    const uint8_t* base;
    size_t blob, up_off, down_off;
    int gu_type, d_type;
    int n_embd, n_ff;
};

// Capacity for 8 routes/token, n_embd <= 4096 and n_ff <= 2048.
// T in [0,1152]; throws std::invalid_argument otherwise. Scratch must be
// device memory aligned to alignof(float), exclusively owned until stream completion.
size_t mtp_moe_scratch_bytes(int T);

// Contiguous token-major x/y [T,n_embd], ids/w [T,8]. Device ids must index
// valid blobs in E.base; duplicate ids are allowed. gu_type/d_type are 10/11
// (Q2_K/Q3_K); dimensions must be positive multiples of 256 within capacity.
// Blob addresses/role offsets must respect Q2_K alignment 4 / Q3_K alignment 2.
// clamp >= 0 (including +infinity). y is overwritten. All buffers are device
// pointers and must not overlap, except x and y may alias. T=0 is a no-op.
// No allocation, host reads of device data, or synchronization; graph-capturable.
// Invalid host arguments throw std::invalid_argument. Caller checks CUDA launch
// and asynchronous errors. stream is a cudaStream_t, nullptr = default stream.
void mtp_moe(const MtpExperts& E, const float* x, const int32_t* ids,
             const float* w, float clamp, float* y, int T, void* scratch, void* stream);

// W8-VRAM (opt-in): the same computation, but route r (= token * 8 + k) reads the blob at the device address
// blobs[r] (a device array of T*8 addresses) instead of E.base + ids[r] * E.blob; E.base is not used and may be null.
// Each blob has the layout of E (up_off / down_off), 256-byte aligned.  The arithmetic and its order are the
// same as mtp_moe's, so equal blob bytes give bitwise equal y.
void mtp_moe_blobs(const MtpExperts& E, const uint64_t* blobs, const float* x,
                   const float* w, float clamp, float* y, int T, void* scratch, void* stream);

// GLMNEXT-26 W226 C1-a (opt-in --mtp-async-h2d): mtp_moe_blobs split in two.  mtp_moe_blobs_routes runs the gate_up
// and down kernels for the n_routes routes listed in routes.r[0..n_routes) only (each r in [0, T*8)), writing their
// rows of scratch at the places mtp_moe_blobs(T) uses (T sizes the layout: out = h + T*8*max_ff); n_routes == 0 is a
// no-op.  After every route of [0, T*8) was computed exactly once (in any grouping), mtp_moe_combine computes y.
// The kernels' bodies are mtp_moe_blobs's lines (same translation unit), so y is bitwise mtp_moe_blobs's y.
// The list is passed by value (32 bytes, a kernel argument).  Invalid host arguments throw std::invalid_argument.
struct MtpRouteList {
    int32_t r[8];
};
void mtp_moe_blobs_routes(const MtpExperts& E, const uint64_t* blobs, const float* x, float clamp, int T,
                          MtpRouteList routes, int n_routes, void* scratch, void* stream);
void mtp_moe_combine(const MtpExperts& E, const float* w, float* y, int T, void* scratch, void* stream);

} // namespace strata::glm
