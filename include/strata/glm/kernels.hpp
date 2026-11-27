// include/strata/glm/kernels.hpp - the GLM-5.3-Flash-specific CUDA kernels of the decode path.
//
// Spec of record: design/spec/glm53_spec_codex.md.  Every kernel here has a NumPy twin in ref/glm/ref.py that
// matches the CPU oracle (design/oracle.md); the parity test (src/glm/kernels_test.cu) checks these kernels
// against the same oracle dumps.  Conventions:
//
//   * activations are F32, row-major, token-major: x[t * width + i];
//   * the 4 hyper-connection streams of one token are contiguous: X[(t * 4 + s) * 4096 + i];
//   * BF16 weights are raw uint16 (the high half of an f32), row-major [rows][cols] as the GGUF stores them
//     (ne0 = cols is the fast axis);
//   * a matvec against a BF16 weight rounds its F32 input to BF16 first - the CPU oracle's contract (BF16's
//     vec_dot_type is BF16); without the rounding the HC coefficients drift ~1e-3 relative;
//   * every call enqueues on the explicit stream and allocates nothing (capturable in a CUDA graph).
#pragma once

#include <cstdint>

namespace strata::glm {

inline constexpr int kEmbd = 4096;       // n_embd
inline constexpr int kHc = 4;            // hyper-connection streams
inline constexpr int kHcMix = 24;        // (2 + hc) * hc coefficients: pre 4, post 4, comb 16
inline constexpr int kKdaHeads = 64;
inline constexpr int kKdaDim = 128;      // KDA head dim = state side
inline constexpr int kKdaInner = kKdaHeads * kKdaDim;   // 8192
inline constexpr int kConv = 4;          // causal conv taps (3 of history)
inline constexpr int kExperts = 288;
inline constexpr int kExpertsUsed = 8;

struct Eps {
    float rms = 9.999999747378752e-6f;   // attention.layer_norm_rms_epsilon: every RMSNorm incl. the HC flat norm
    float hc = 9.999999974752427e-7f;    // hyper_connection.epsilon: pre bias and the Sinkhorn denominators
    float l2 = 1e-6f;                    // KDA q/k L2 norm (added to the SUM of squares)
};

// ---- mHC (DeepSeek-V4 hyper-connections, deepseek4.cpp:319-452) ----------------------------------------------

/// Per token: z = bf16(RMS(flatten(X))) over all 16384 values (no gamma); M = fn @ z (24 values);
/// pre = sigmoid(M[0:4]*scale[0] + base[0:4]) + eps_hc;  post = 2*sigmoid(M[4:8]*scale[1] + base[4:8]);
/// comb = Sinkhorn(M[8:24]*scale[2] + base[8:24]) as [dst][src] (linear index dst + 4*src in M);
/// U = sum_s pre[s] * X[s].
///   X [T,4,4096] F32, fn [24][16384] BF16, scale [3] F32, base [24] F32 -> U [T,4096], post [T,4], comb [T,4,4].
/// scratch (device, hc_pre_scratch_floats() floats, owned by the caller's stream): with it, T <= 8 runs split over
/// many blocks (one block per token uses one SM: 33 us per call on the RTX 5090); without it, one block per token.
void hc_pre(const float* X, const uint16_t* fn, const float* scale, const float* base, float* U, float* post,
            float* comb, int T, Eps eps, void* stream, float* scratch = nullptr);
size_t hc_pre_scratch_floats();

/// out[t,dst,:] = Y[t,:] * post[t,dst] + sum_src comb[t,dst,src] * R[t,src,:]   (src ascending, the reference order)
void hc_post(const float* Y, const float* R, const float* post, const float* comb, float* out, int T, void* stream);

/// out[t,:] = mean over the 4 streams (((s0 + s1) + s2) + s3) * 0.25
void hc_mean(const float* X, float* out, int T, void* stream);

// ---- norms and small element-wise ops ------------------------------------------------------------------------

/// y[t,:] = x[t,:] / sqrt(mean(x^2) + eps) * w   over rows of `width` (w shared by all rows; null = no gamma).
void rms_norm(const float* x, const float* w, float* y, int rows, int width, float eps, void* stream);

/// Opt-in version that issues a thread's loads together; the production binary's exact operations and order
/// (bitwise equal to rms_norm for every input; same launch geometry and arguments).
void rms_norm_batch(const float* x, const float* w, float* y, int rows, int width, float eps, void* stream);

/// h[i] = silu(min(g[i], limit)) * clamp(u[i], -limit, limit)   (GLM: the gate is clamped BEFORE the SiLU)
void swiglu_clamp(const float* g, const float* u, float* h, int64_t n, float limit, void* stream);

// ---- MoE router -----------------------------------------------------------------------------------------------

/// logits = W @ U (W F32 [288][4096]); p = sigmoid(logits); ids = top-8 of p + bias (ties: lower index);
/// weights = p[ids] / max(sum, 2^-14) * scale.   U [T,4096] -> logits [T,288], ids [T,8], weights [T,8].
void router(const float* U, const float* W, const float* bias, float* logits, int32_t* ids, float* weights, int T,
            float scale, void* stream);

// ---- KDA (kimi delta attention) --------------------------------------------------------------------------------

/// Causal depthwise conv over one of q/k/v, then SiLU.  x [T,8192] (the projection output), w [8192][4] (tap 0 =
/// oldest), hist [3][8192] (the last three projection rows before this call; updated to the last three after it)
/// -> y [T,8192].  The history holds pre-SiLU projection values.  hist0 (optional, T >= 2): the history as it is
/// after the first token (speculative decoding rolls back to it when the second token is rejected); hist1 (optional,
/// T >= 3): after the second (MTP depth 2: the third token rejected).
void kda_conv(const float* x, const float* w, float* hist, float* y, int T, void* stream, float* hist0 = nullptr,
              float* hist1 = nullptr);

/// z [T,8192] = f_b(f_a(x)) (computed by the caller), dt_bias [8192], A [64] (the stored -exp(A_log)):
/// g[t,h,i] = lower * sigmoid(-(z + dt_bias) * A[h]).   beta_logit [T,64] -> beta = sigmoid(beta_logit) in place.
void kda_gates(const float* z, const float* dt_bias, const float* A, float* g, float* beta, int T, float lower,
               void* stream);

/// The recurrence over T tokens, in place on `state` [64][128 key i][128 value j] F32:
///   q, k L2-normalised per head here (eps on the sum of squares);  S[i,:] *= exp(g[i]);  pred = S^T k;
///   delta = beta * (v - pred);  S += k delta^T;  o = S^T q / sqrt(128).
/// q, k, v, g [T,64,128], beta [T,64] -> o [T,64,128].  state0 (optional, T >= 2): the state after the first token;
/// state1 (optional, T >= 3): after the second.
void kda_recurrence(float* state, const float* q, const float* k, const float* v, const float* g,
                    const float* beta, float* o, int T, float eps_l2, void* stream, float* state0 = nullptr,
                    float* state1 = nullptr);

/// Register-state version with the production binary's exact FMA order (bitwise equal to kda_recurrence; the
/// engine's default since 2026-10-05, kda_recurrence stays for the switch kda_legacy).
void kda_recurrence_reg(float* state, const float* q, const float* k, const float* v, const float* g,
                        const float* beta, float* o, int T, float eps_l2, void* stream, float* state0 = nullptr,
                        float* state1 = nullptr);

/// Experimental prompt-only two-kernel path, 64<=T<=2048, no speculative snapshot.
/// First call destructively normalizes q/k and replaces g by exp(g); distinct F32 [T,64,128]
/// buffers only. Caller checks launch status before the second call and never retries the old path
/// after preparation. State/output/beta/v use the original layouts, all allocations nonaliasing.
/// Same-stream split recurrence owns four disjoint 32-column groups per head; tokens remain sequential.
void kda_prepare_prompt(float* q,float* k,float* g,int T,float eps_l2,void* stream);
void kda_recurrence_value_split(float* state,const float* q,const float* k,const float* v,
                                const float* exp_g,const float* beta,float* o,int T,void* stream);

/// y[t,h,:] = RMS(o[t,h,:]) * w[:] * sigmoid(g2[t,h,:])   (w [128] shared by all 64 heads)
void kda_out_gate(const float* o, const float* w, const float* g2, float* y, int T, float eps, void* stream);

// ---- W8-SMALL: opt-in latency versions (default off; the engine keeps calling the functions above) -------------

/// router with the top-8 found by ranks: one thread per expert (288) counts the experts ahead of it in the order
/// (p + bias descending, lower index first) - the same order as router_select's 8 warp rounds, so the same ids in
/// the same order and the same weights (lane 0's sum in that order).  A NaN in p + bias falls back to the original
/// warp loop inside the same kernel (its "never selected / index 288" behaviour is kept).
void router_par(const float* U, const float* W, const float* bias, float* logits, int32_t* ids, float* weights, int T,
                float scale, void* stream);

/// kda_recurrence_reg with each head's 128 value columns in four CTAs of 32 (grid 64 x 4): the column arithmetic is
/// the same code; each CTA recomputes the head's q / k norms with the same warp trees and the same 4-term order as
/// block_sum.  Same eleven arguments (decode graph updates rewrite 0 / 9 / 10).
void kda_recurrence_reg_split(float* state, const float* q, const float* k, const float* v, const float* g,
                              const float* beta, float* o, int T, float eps_l2, void* stream, float* state0 = nullptr,
                              float* state1 = nullptr);

/// The draft's (argmax, softmax p) as engine.cu's argmax_p_kernel (1 CTA of 1024 threads), spread over CTAs.  The
/// 1024 per-thread strides, each thread's double sum in index order and the 1024-leaf tree are kept, so p is bitwise
/// the same; the argmax (max, then the lowest index) does not depend on the order.  scratch: argmax_p_split_scratch()
/// bytes of device memory.  out: { int32 id; float p; } (DraftPick's layout).
struct ArgmaxPick { int32_t id; float p; };
size_t argmax_p_split_scratch();
void argmax_p_split(const float* v, int n, ArgmaxPick* out, void* scratch, void* stream);

}  // namespace strata::glm
