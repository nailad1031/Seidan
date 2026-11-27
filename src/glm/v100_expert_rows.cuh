// src/glm/v100_expert_rows.cuh - the V100's decode-sized grouped experts, faster on sm_70 than iq_kernels.cu's
// one-warp-per-row kernels (design/tools/v100_expert_probe.cu: a T = 3 job 365 -> 251 us, T = 1 129 -> 117 us).
//
// Included right after iq_kernels.cu in the same translation unit (its block types, grids, Fmt, row_dot, warp_sum,
// swiglu / q8_1 kernels).  A warp takes R consecutive rows; each call (32 weights) loads the activations once for
// all of them and decodes each weight call once for all of the group's entries (NE at most: one per token).  Per
// (row, entry) a lane sums the same calls in the same order as row_dot and the warp reduces the same way, so the
// results are bitwise the same as native_expert_grouped's.
namespace {

// The activations of one call: a q8_1 block's 8 ints (the call's index in its weight block = its q8_1 block for
// these formats) and its scale.
struct XU { int u[8]; float dx; };
__device__ __forceinline__ XU load_xu(const block_q8_1* b) {
    XU x;
#pragma unroll
    for (int l = 0; l < 8; ++l) x.u[l] = get_int_b4(b->qs, l);
    x.dx = __low2float(b->ds);
    return x;
}

// The weight halves of vec_dot_iq2_s / iq3_s / iq4_xs_q8_1 (iq_kernels.cu), then the dot with one activation block:
// the same integer and float operations.
struct WIq2s { int gl[4], gh[4]; int ls0, ls1; float dw; };
__device__ __forceinline__ WIq2s decode_w(const block_iq2_s* bq2, int iqs, WIq2s) {
    WIq2s w;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    w.ls0 = bq2->scales[iqs / 2] & 0x0F;
    w.ls1 = bq2->scales[iqs / 2] >> 4;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        w.gl[l0 / 2] = __vsub4(grid_pos[0] ^ signs0, signs0);
        w.gh[l0 / 2] = __vsub4(grid_pos[1] ^ signs1, signs1);
    }
    w.dw = __half2float(bq2->d);
    return w;
}
__device__ __forceinline__ float dot_w(const WIq2s& w, const XU& x) {
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(w.gl[l0 / 2], x.u[l0], sumi0);
            sumi0 = ggml_cuda_dp4a(w.gh[l0 / 2], x.u[l0 + 1], sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(w.gl[l0 / 2], x.u[l0], sumi1);
            sumi1 = ggml_cuda_dp4a(w.gh[l0 / 2], x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * w.ls0 + sumi1 * w.ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = w.dw * x.dx;
    return d * sumi;
}
struct WIq3s { int gl[4], gh[4]; int scale; float dw; };
__device__ __forceinline__ WIq3s decode_w(const block_iq3_s* bq3, int iqs, WIq3s) {
    WIq3s w;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        w.gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
        w.gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
    w.scale = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    w.dw = __half2float(bq3->d);
    return w;
}
__device__ __forceinline__ float dot_w(const WIq3s& w, const XU& x) {
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        sumi = ggml_cuda_dp4a(w.gl[l0 / 2], x.u[l0], sumi);
        sumi = ggml_cuda_dp4a(w.gh[l0 / 2], x.u[l0 + 1], sumi);
    }
    sumi *= w.scale;
    const float d = w.dw * x.dx;
    return d * sumi;
}
struct WIq4xs { int vx[4], vy[4]; int ls; float dw; };
__device__ __forceinline__ WIq4xs decode_w(const block_iq4_xs* bq4, int iqs, WIq4xs) {
    WIq4xs w;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        w.vx[j] = v.x;
        w.vy[j] = v.y;
    }
    w.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    w.dw = __half2float(bq4->d);
    return w;
}
__device__ __forceinline__ float dot_w(const WIq4xs& w, const XU& x) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sumi = ggml_cuda_dp4a(w.vx[j], x.u[j + 0], sumi);
        sumi = ggml_cuda_dp4a(w.vy[j], x.u[j + 4], sumi);
    }
    sumi *= w.ls - 32;
    const float d = w.dw * x.dx;
    return d * sumi;
}
// GLM53FLASH-87: the Q2 file's formats, the weight halves of vec_dot_iq2_xxs / iq3_xxs_q8_1 (iq_kernels.cu) split the
// same way (the same integer and float operations, in the same order).
struct WIq2xxs { int g0[4], g1[4]; int ls; float dw; };
__device__ __forceinline__ WIq2xxs decode_w(const block_iq2_xxs* bq2, int iqs, WIq2xxs) {
    WIq2xxs w;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        w.g0[k0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        w.g1[k0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
    w.ls = aux32 >> 27 | 1;
    w.dw = __half2float(bq2->d);
    return w;
}
__device__ __forceinline__ float dot_w(const WIq2xxs& w, const XU& x) {
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        sumi = ggml_cuda_dp4a(w.g0[k0 / 2], x.u[k0 + 0], sumi);
        sumi = ggml_cuda_dp4a(w.g1[k0 / 2], x.u[k0 + 1], sumi);
    }
    sumi = sumi * w.ls / 8;
    const float d = w.dw * x.dx;
    return d * sumi;
}
struct WIq3xxs { int gl[4], gh[4]; int ls; float dw; };
__device__ __forceinline__ WIq3xxs decode_w(const block_iq3_xxs* bq3, int iqs, WIq3xxs) {
    WIq3xxs w;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        w.gl[l0 / 2] = __vsub4(grid_pos.x ^ signs0, signs0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        w.gh[l0 / 2] = __vsub4(grid_pos.y ^ signs1, signs1);
    }
    w.ls = aux32 >> 28;
    w.dw = __half2float(bq3->d);
    return w;
}
__device__ __forceinline__ float dot_w(const WIq3xxs& w, const XU& x) {
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        sumi = ggml_cuda_dp4a(w.gl[l0 / 2], x.u[l0], sumi);
        sumi = ggml_cuda_dp4a(w.gh[l0 / 2], x.u[l0 + 1], sumi);
    }
    sumi = (w.ls * sumi + sumi / 2) / 2;
    const float d = w.dw * x.dx;
    return d * sumi;
}
template<int TY> struct Rows;
template<> struct Rows<16> { using B = block_iq2_xxs; using W = WIq2xxs; };
template<> struct Rows<18> { using B = block_iq3_xxs; using W = WIq3xxs; };
template<> struct Rows<21> { using B = block_iq3_s; using W = WIq3s; };
template<> struct Rows<22> { using B = block_iq2_s; using W = WIq2s; };
template<> struct Rows<23> { using B = block_iq4_xs; using W = WIq4xs; };

// R rows of one weight matrix (row stride `row_bytes`) against the group's entries: s[rr][j] over the lane's calls.
// The q8_1 block of call k is x + kbx * 8 + k % 8 (qk 256, 8 calls per weight block, 32 values per call).
template<int TY, int R, int NE>
__device__ __forceinline__ void rows_dot(const uint8_t* w0, size_t row_bytes, const block_q8_1* const (&xe)[NE], int ne,
                                         int nb, int lane, float (&s)[R][NE]) {
    using F = Fmt<TY>;
    static_assert(F::qk == 256 && F::ipb == 8, "a call = one q8_1 block");
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int j = 0; j < NE; ++j) s[rr][j] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        XU x[NE];
#pragma unroll
        for (int j = 0; j < NE; ++j) if (j < ne) x[j] = load_xu(xe[j] + kbx * (F::qk / 32) + k % F::ipb);
#pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            const auto* blk = (const typename Rows<TY>::B*) (w0 + (size_t) rr * row_bytes) + kbx;
            const auto w = decode_w(blk, iqs, typename Rows<TY>::W{});
#pragma unroll
            for (int j = 0; j < NE; ++j) if (j < ne) s[rr][j] += dot_w(w, x[j]);
        }
    }
}

template<int TG, int R, int NE>
__global__ void __launch_bounds__(256) gu_rows_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                      const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                      const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
                                                      NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * R;     // R rows, all gate or all up (n_ff % R == 0)
    if (row0 >= 2 * L.n_ff) return;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - (int) L.n_ff : row0;
    const uint8_t* w0 = (const uint8_t*) grp_ptr[g] + (is_up ? L.up_off : 0) + (size_t) r0 * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1], ne = min(e1 - e0, NE);
    const block_q8_1* xe[NE];
#pragma unroll
    for (int j = 0; j < NE; ++j) xe[j] = xq + (size_t) ent_tok[e0 + min(j, ne - 1)] * xb;
    float s[R][NE];
    rows_dot<TG, R, NE>(w0, L.gu_row, xe, ne, nb, lane, s);
    float* dst = is_up ? up : gate;
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int j = 0; j < NE; ++j) {
            if (j >= ne) break;
            const float v = warp_sum(s[rr][j]);
            if (lane == 0) dst[(size_t) (e0 + j) * L.n_ff + r0 + rr] = v;
        }
}
template<int TD, int R, int NE>
__global__ void __launch_bounds__(256) down_rows_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
                                                        NativeExpertLayout L, float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 8 + warp) * R;
    if (r0 >= L.n_embd) return;
    const uint8_t* w0 = (const uint8_t*) grp_ptr[g] + L.down_off + (size_t) r0 * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1], ne = min(e1 - e0, NE);
    const block_q8_1* xe[NE];
#pragma unroll
    for (int j = 0; j < NE; ++j) xe[j] = hq + (size_t) (e0 + min(j, ne - 1)) * hb;
    float s[R][NE];
    rows_dot<TD, R, NE>(w0, L.d_row, xe, ne, nb, lane, s);
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
        for (int j = 0; j < NE; ++j) {
            if (j >= ne) break;
            const float v = warp_sum(s[rr][j]);
            if (lane == 0) out[(size_t) ent_dst[e0 + j] * L.n_embd + r0 + rr] = v;
        }
}

constexpr int kRowsR = 4;      // rows per warp (probe: 4 beat 1 / 2 / 8 on the V100)

template<int TG, int TD, int NE>
void expert_rows_impl(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t groups,
                      int64_t entries, const void* x_q8_1, void* scratch, float* out, cudaStream_t s) {
    constexpr int R = kRowsR;
    const size_t f = (size_t) entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const dim3 ggu((unsigned) ((2 * L.n_ff + 8 * R - 1) / (8 * R)), (unsigned) groups);
    gu_rows_kernel<TG, R, NE><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    check("expert_rows/gu");
    const long long nh = (long long) entries * L.n_ff;
    swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh, L.clamp);
    quantize_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(h, hq, nh);
    const dim3 gd((unsigned) ((L.n_embd + 8 * R - 1) / (8 * R)), (unsigned) groups);
    down_rows_kernel<TD, R, NE><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    check("expert_rows/down");
}
// GLMNEXT-26 W234 build 4 Part 2 (opt-in STRATA_GLM_V100_GRAPH=1): the job as one captured graph per (formats, T, NE,
// bucket).  The entry count and the layer's clamp come from the device (V100Tier's Meta::count / Meta::clamp), the
// grids are sized for the bucket cap (4 / 8 / 16 / 32 entries; groups <= entries <= cap): the rows kernels already
// return for g >= *n_groups, the two element kernels below for i >= *n_entries * n_ff.  Their arithmetic is
// swiglu_entries_kernel's / quantize_q8_1_kernel's line for line; n_ff (2048) is a multiple of 256, so the guard is
// block-uniform and every __shfl_xor_sync sees all 32 lanes.
__global__ void swiglu_entries_indirect_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                               float* __restrict__ h, const int32_t* __restrict__ n_entries,
                                               long long n_ff, const float* __restrict__ clamp_ptr) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long) *n_entries * n_ff) return;
    float g = gate[i], u = up[i];
    const float clamp = *clamp_ptr;
    if (clamp > 0.0f) {                  // as swiglu_entries_kernel (iq_kernels.cu)
        g = fminf(g, clamp);
        u = fminf(fmaxf(u, -clamp), clamp);
    }
    h[i] = (g / (1.0f + __expf(-g))) * u;
}
__global__ void quantize_q8_1_indirect_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                              const int32_t* __restrict__ n_entries, long long n_ff) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long) *n_entries * n_ff) return;
    const float xi = x[i];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = make_half2(d, sum);
}
// expert_rows_impl with the bucket's fixed scratch offsets and grids (cap entries, cap groups at most)
template<int TG, int TD, int NE>
void expert_rows_graph_impl(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                            const int32_t* n_entries, const float* clamp_ptr, int cap, const void* x_q8_1,
                            void* scratch, float* out, cudaStream_t s) {
    constexpr int R = kRowsR;
    const size_t f = (size_t) cap * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const unsigned cap_groups = (unsigned) cap;            // W233 M2: groups <= count <= cap
    const dim3 ggu((unsigned) ((2 * L.n_ff + 8 * R - 1) / (8 * R)), cap_groups);
    gu_rows_kernel<TG, R, NE><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    check("expert_rows_graph/gu");
    const long long cap_nh = (long long) cap * L.n_ff;
    swiglu_entries_indirect_kernel<<<(unsigned) ((cap_nh + 255) / 256), 256, 0, s>>>(gate, up, h, n_entries, L.n_ff, clamp_ptr);
    quantize_q8_1_indirect_kernel<<<(unsigned) ((cap_nh + 255) / 256), 256, 0, s>>>(h, hq, n_entries, L.n_ff);
    const dim3 gd((unsigned) ((L.n_embd + 8 * R - 1) / (8 * R)), cap_groups);
    down_rows_kernel<TD, R, NE><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    check("expert_rows_graph/down");
}
template<int TG, int TD>
void expert_rows_graph_ne(int max_group, const NativeExpertLayout& L, const unsigned long long* p, const int32_t* st,
                          const int32_t* ng, const int32_t* dst, const int32_t* tok, const int32_t* ne, const float* c,
                          int cap, const void* x, void* scr, float* out, cudaStream_t s) {
    if (max_group <= 1) expert_rows_graph_impl<TG, TD, 1>(L, p, st, ng, dst, tok, ne, c, cap, x, scr, out, s);
    else if (max_group == 2) expert_rows_graph_impl<TG, TD, 2>(L, p, st, ng, dst, tok, ne, c, cap, x, scr, out, s);
    else if (max_group == 3) expert_rows_graph_impl<TG, TD, 3>(L, p, st, ng, dst, tok, ne, c, cap, x, scr, out, s);
    else expert_rows_graph_impl<TG, TD, 4>(L, p, st, ng, dst, tok, ne, c, cap, x, scr, out, s);
}

template<int TG, int TD>
void expert_rows_ne(int max_group, const NativeExpertLayout& L, const unsigned long long* p, const int32_t* st,
                    const int32_t* ng, const int32_t* dst, const int32_t* tok, int64_t g, int64_t e, const void* x,
                    void* scr, float* out, cudaStream_t s) {
    if (max_group <= 1) expert_rows_impl<TG, TD, 1>(L, p, st, ng, dst, tok, g, e, x, scr, out, s);
    else if (max_group == 2) expert_rows_impl<TG, TD, 2>(L, p, st, ng, dst, tok, g, e, x, scr, out, s);
    else if (max_group == 3) expert_rows_impl<TG, TD, 3>(L, p, st, ng, dst, tok, g, e, x, scr, out, s);
    else expert_rows_impl<TG, TD, 4>(L, p, st, ng, dst, tok, g, e, x, scr, out, s);
}

}  // namespace

/// native_expert_grouped for decode-sized jobs with the exact counts (groups / entries known on the host, at most
/// four entries per group) and GLM's formats (gate/up IQ2_S or IQ3_S, down IQ3_S or IQ4_XS); false: not handled
/// (the caller uses native_expert_grouped).  Bitwise the same results.
bool native_expert_rows(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t groups,
                               int64_t entries, int max_group, const void* x_q8_1, void* scratch, float* out, void* stream) {
    if (groups <= 0 || entries <= 0 || max_group < 1 || max_group > 4 || L.n_ff % (8 * kRowsR) || L.n_embd % (8 * kRowsR))
        return false;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == 22 && L.d_type == 21) expert_rows_ne<22, 21>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, entries, x_q8_1, scratch, out, s);
    else if (L.gu_type == 22 && L.d_type == 23) expert_rows_ne<22, 23>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, entries, x_q8_1, scratch, out, s);
    else if (L.gu_type == 21 && L.d_type == 23) expert_rows_ne<21, 23>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, entries, x_q8_1, scratch, out, s);
    else if (L.gu_type == 21 && L.d_type == 21) expert_rows_ne<21, 21>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, entries, x_q8_1, scratch, out, s);
    // GLM53FLASH-87: the Q2 file (IQ2_XXS gate/up; IQ3_XXS or IQ4_XS down)
    else if (L.gu_type == 16 && L.d_type == 18) expert_rows_ne<16, 18>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, entries, x_q8_1, scratch, out, s);
    else if (L.gu_type == 16 && L.d_type == 23) expert_rows_ne<16, 23>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, groups, entries, x_q8_1, scratch, out, s);
    else return false;
    return true;
}

/// W234 Part 2: native_expert_rows handles these formats and sizes (the graph path needs the same kernels)
bool native_expert_rows_supported(const NativeExpertLayout& L) noexcept {
    if (L.n_ff % (8 * kRowsR) || L.n_embd % (8 * kRowsR) || L.n_ff % 256) return false;
    return (L.gu_type == 22 && (L.d_type == 21 || L.d_type == 23)) || (L.gu_type == 21 && (L.d_type == 23 || L.d_type == 21)) ||
           (L.gu_type == 16 && (L.d_type == 18 || L.d_type == 23));
}
/// W234 Part 2 (opt-in, for stream capture): native_expert_rows with the entry count and the clamp on the device and
/// grids for `cap` entries (cap <= the scratch's capacity, groups <= entries <= cap at run time); false if not handled.
/// L.clamp is not read (the caller passes 0).  Bitwise the same results as native_expert_rows for the same job.
bool native_expert_rows_graph(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                              const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                              const int32_t* n_entries, const float* clamp, int cap, int max_group, const void* x_q8_1,
                              void* scratch, float* out, void* stream) {
    if (cap <= 0 || max_group < 1 || max_group > 4 || !native_expert_rows_supported(L)) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == 22 && L.d_type == 21) expert_rows_graph_ne<22, 21>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, n_entries, clamp, cap, x_q8_1, scratch, out, s);
    else if (L.gu_type == 22 && L.d_type == 23) expert_rows_graph_ne<22, 23>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, n_entries, clamp, cap, x_q8_1, scratch, out, s);
    else if (L.gu_type == 21 && L.d_type == 23) expert_rows_graph_ne<21, 23>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, n_entries, clamp, cap, x_q8_1, scratch, out, s);
    else if (L.gu_type == 21 && L.d_type == 21) expert_rows_graph_ne<21, 21>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, n_entries, clamp, cap, x_q8_1, scratch, out, s);
    else if (L.gu_type == 16 && L.d_type == 18) expert_rows_graph_ne<16, 18>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, n_entries, clamp, cap, x_q8_1, scratch, out, s);
    else if (L.gu_type == 16 && L.d_type == 23) expert_rows_graph_ne<16, 23>(max_group, L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, n_entries, clamp, cap, x_q8_1, scratch, out, s);
    else return false;
    return true;
}
