// src/glm/native_dispatch_cuda_test.cu - synthetic CUDA dispatch, multi-device probe isolation,
// capture safety, and dense/grouped parity test (no model weights required).
// Inherits top-level CMAKE_CUDA_ARCHITECTURES (e.g. 70;75;80;86;89;120).
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {

enum class ExpectTcMode { Auto, ForceOff, ForceOn };

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

struct DevBuf {
    void* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t bytes) : n(bytes) {
        if (n) ck(cudaMalloc(&p, n), "cudaMalloc");
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <class T>
    T* as() const {
        return static_cast<T*>(p);
    }
    void upload(const void* src, size_t bytes) const {
        ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
        ck(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize H2D");
    }
    void download(void* dst, size_t bytes) const {
        ck(cudaMemcpy(dst, p, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }
};

struct GraphGuard {
    cudaGraph_t g = nullptr;
    ~GraphGuard() {
        if (g) (void) cudaGraphDestroy(g);
    }
};

struct GraphExecGuard {
    cudaGraphExec_t e = nullptr;
    ~GraphExecGuard() {
        if (e) (void) cudaGraphExecDestroy(e);
    }
};

bool expected_tc_for_device(const cudaDeviceProp& prop, const K::NativeInt8TcEnv& env,
                            ExpectTcMode mode, bool is_target_dev) {
    if (mode == ExpectTcMode::ForceOff) return false;
    if (mode == ExpectTcMode::ForceOn && is_target_dev) return true;
    return prop.major >= 12 && !env.disabled;
}

std::vector<const void*> collect_kernel_funcs(cudaGraph_t g) {
    size_t n_nodes = 0;
    ck(cudaGraphGetNodes(g, nullptr, &n_nodes), "cudaGraphGetNodes count");
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    if (n_nodes > 0) {
        ck(cudaGraphGetNodes(g, nodes.data(), &n_nodes), "cudaGraphGetNodes list");
    }
    std::vector<const void*> funcs;
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
        ck(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
        if (type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams params{};
            ck(cudaGraphKernelNodeGetParams(node, &params), "cudaGraphKernelNodeGetParams");
            funcs.push_back(params.func);
        }
    }
    return funcs;
}

template <class Fn>
std::vector<const void*> capture_kernel_funcs(cudaStream_t s, Fn&& fn, GraphGuard* out_graph = nullptr) {
    GraphGuard local_g;
    GraphGuard& gg = out_graph ? *out_graph : local_g;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    fn();
    ck(cudaStreamEndCapture(s, &gg.g), "cudaStreamEndCapture");
    return collect_kernel_funcs(gg.g);
}

// Deterministic small finite FP16 scales so synthetic GGUF blocks never contain NaN/Inf/overflow.
uint16_t pick_fp16_scale(std::mt19937& rng) {
    static constexpr uint16_t kScales[] = {
        0x2C00u,  // +0.0625
        0x3000u,  // +0.125
        0x3400u,  // +0.25
        0xAC00u,  // -0.0625
        0xB000u,  // -0.125
        0xB400u,  // -0.25
    };
    return kScales[rng() % (sizeof(kScales) / sizeof(kScales[0]))];
}

void write_u16(uint8_t* dst, uint16_t v) { std::memcpy(dst, &v, sizeof(v)); }

std::vector<uint8_t> make_synthetic_weights(int ggml_type, int64_t n_in, int64_t n_out, uint32_t seed) {
    const size_t row_bytes = K::native_mmvq_weight_bytes(ggml_type, int(n_in), 1);
    std::vector<uint8_t> buf(row_bytes * size_t(n_out));
    std::mt19937 rng(seed);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = uint8_t(rng() & 0xFFu);

    const int blk_elems = (ggml_type == 8) ? 32 : (ggml_type == 42 ? 64 : 256);
    const size_t blk_bytes = row_bytes / size_t(n_in / blk_elems);
    const size_t n_blocks = buf.size() / blk_bytes;

    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * blk_bytes;
        const uint16_t d = pick_fp16_scale(rng);
        switch (ggml_type) {
            case 8:   // block_q8_0: d at offset 0
            case 16:  // block_iq2_xxs: d at offset 0
            case 18:  // block_iq3_xxs: d at offset 0
            case 21:  // block_iq3_s: d at offset 0
            case 22:  // block_iq2_s: d at offset 0
            case 23:  // block_iq4_xs: d at offset 0
                write_u16(p, d);
                break;
            case 14:  // block_q6_K: 210 B, fp16 d at offset 208
                write_u16(p + 208, d);
                break;
            case 11:  // block_q3_K: 110 B, fp16 d at offset 108
                write_u16(p + 108, d);
                break;
            case 12:  // block_q4_K: half2 dm at offset 0
                write_u16(p + 0, d);
                write_u16(p + 2, pick_fp16_scale(rng));
                break;
            case 13:  // block_q5_K: half2 dm at offset 0
                write_u16(p + 0, d);
                write_u16(p + 2, pick_fp16_scale(rng));
                break;
            default:
                break;
        }
    }
    return buf;
}

std::vector<float> make_inputs(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> x(n);
    for (float& v : x) v = dist(rng);
    return x;
}

struct CompareStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t nonfinite = 0;
    size_t bit_diffs = 0;
};

CompareStats compare_outputs(const std::vector<float>& actual, const std::vector<float>& ref) {
    CompareStats s;
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(ref[i])) {
            ++s.nonfinite;
            continue;
        }
        uint32_t ba = 0, br = 0;
        std::memcpy(&ba, &actual[i], 4);
        std::memcpy(&br, &ref[i], 4);
        if (ba != br) ++s.bit_diffs;
        const double d = double(actual[i]) - double(ref[i]);
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        diff2 += d * d;
        ref2 += double(ref[i]) * double(ref[i]);
    }
    s.rel_l2 = ref2 > 0.0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
    return s;
}

void assert_probe_expectations(int d, const cudaDeviceProp& prop, const K::NativeInt8TcEnv& env,
                               ExpectTcMode mode, bool is_target_dev,
                               const K::NativeInt8TcProbe& dp, const K::NativeInt8TcProbe& gp,
                               const char* stage) {
    const bool expect_tc = expected_tc_for_device(prop, env, mode, is_target_dev);
    if (dp.device != d || gp.device != d) {
        throw std::runtime_error(std::string(stage) + ": probe device mismatch");
    }
    if (dp.cc_major != prop.major || dp.cc_minor != prop.minor ||
        gp.cc_major != prop.major || gp.cc_minor != prop.minor) {
        throw std::runtime_error(std::string(stage) + ": probe CC mismatch");
    }
    if (prop.major < 12) {
        if (dp.available || gp.available) {
            throw std::runtime_error(std::string(stage) + ": non-sm_120 device admitted native INT8 TC");
        }
        if (!env.disabled && (std::strcmp(dp.reason, "requires_sm_120") != 0 ||
                              std::strcmp(gp.reason, "requires_sm_120") != 0)) {
            throw std::runtime_error(std::string(stage) + ": unexpected non-sm_120 probe reason");
        }
    }
    if (env.disabled && (dp.available || gp.available)) {
        throw std::runtime_error(std::string(stage) + ": env_off failed to disable native INT8 TC");
    }
    if (dp.available != expect_tc || gp.available != expect_tc) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "%s: device=%d cc=%d.%d expected_tc=%d got dense=%d(bin=%d,ptx=%d,reason=%s) "
                      "grouped=%d(bin=%d,ptx=%d,reason=%s)",
                      stage, d, prop.major, prop.minor, int(expect_tc),
                      int(dp.available), dp.binary_version, dp.ptx_version, dp.reason,
                      int(gp.available), gp.binary_version, gp.ptx_version, gp.reason);
        throw std::runtime_error(msg);
    }
    if (expect_tc && (dp.binary_version < 120 || dp.ptx_version < 120 ||
                      gp.binary_version < 120 || gp.ptx_version < 120)) {
        throw std::runtime_error(std::string(stage) + ": TC admitted without binaryVersion/ptxVersion >= 120");
    }
}

void test_probe_all_devices(int target_dev, ExpectTcMode mode) {
    int count = 0;
    ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count <= 0) throw std::runtime_error("no CUDA devices available");

    const K::NativeInt8TcEnv env = K::read_native_int8_tc_env();
    std::vector<cudaDeviceProp> props(static_cast<size_t>(count));
    for (int d = 0; d < count; ++d) {
        ck(cudaGetDeviceProperties(&props[size_t(d)], d), "cudaGetDeviceProperties");
    }

    // Multi-GPU cross-device probe test: keep current device pinned to a non-sm_120 GPU (if present,
    // else target_dev) and explicitly probe every device without pre-switching, verifying current device
    // is preserved. When --device points to V100 on a 5090+V100 host, device 0 (5090)
    // is still cold here, directly exercising cold cross-device switch + restore.
    int anchor_dev = target_dev;
    for (int d = 0; d < count; ++d) {
        if (props[size_t(d)].major < 12) {
            anchor_dev = d;
            break;
        }
    }
    ck(cudaSetDevice(anchor_dev), "cudaSetDevice anchor");

    std::vector<K::NativeInt8TcProbe> dense_first(static_cast<size_t>(count));
    std::vector<K::NativeInt8TcProbe> grouped_first(static_cast<size_t>(count));
    for (int d = 0; d < count; ++d) {
        const auto dp = K::native_dense_tensor_core_probe(d);
        const auto gp = K::native_grouped_tensor_core_probe(d);
        int after_dev = -1;
        ck(cudaGetDevice(&after_dev), "cudaGetDevice after explicit probe");
        if (after_dev != anchor_dev) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "explicit probe(%d) mutated current device from %d to %d", d, anchor_dev, after_dev);
            throw std::runtime_error(msg);
        }
        dense_first[size_t(d)] = dp;
        grouped_first[size_t(d)] = gp;

        std::printf("PROBE device=%d anchor=%d name=\"%s\" cc=%d.%d dense_tc=%d(bin=%d,ptx=%d,reason=%s) "
                    "grouped_tc=%d(bin=%d,ptx=%d,reason=%s)\n",
                    d, anchor_dev, props[size_t(d)].name, props[size_t(d)].major, props[size_t(d)].minor,
                    int(dp.available), dp.binary_version, dp.ptx_version, dp.reason,
                    int(gp.available), gp.binary_version, gp.ptx_version, gp.reason);

        assert_probe_expectations(d, props[size_t(d)], env, mode, d == target_dev, dp, gp, "probe_all");
    }

    // Re-query in reverse order with current device set to each queried device to verify cache isolation.
    for (int d = count - 1; d >= 0; --d) {
        ck(cudaSetDevice(d), "cudaSetDevice reverse");
        const auto dp = K::native_dense_tensor_core_probe(d);
        const auto gp = K::native_grouped_tensor_core_probe(d);
        if (dp.available != dense_first[size_t(d)].available ||
            gp.available != grouped_first[size_t(d)].available ||
            dp.binary_version != dense_first[size_t(d)].binary_version ||
            gp.binary_version != grouped_first[size_t(d)].binary_version) {
            throw std::runtime_error("per-device probe cache cross-contamination detected");
        }
    }
}

void test_capture_safety(int dev, ExpectTcMode mode) {
    ck(cudaSetDevice(dev), "cudaSetDevice capture");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties capture");
    const K::NativeInt8TcEnv env = K::read_native_int8_tc_env();
    const bool expect_tc = expected_tc_for_device(prop, env, mode, true);

    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

    // 1. Dense uncached capture deferral fixture (T=64 >= 64)
    const int ni = 256, no = 35, nt = 64;
    const auto hw = make_synthetic_weights(8, ni, no, 101u);
    const auto hx = make_inputs(size_t(nt) * size_t(ni), 102u);
    DevBuf dw(hw.size()), dx(hx.size() * 4), dq(K::native_gemm_q8_1_bytes(ni, nt));
    const size_t dy_elems = size_t(nt) * size_t(no);
    DevBuf dy_cold(dy_elems * 4), dy_ref(dy_elems * 4), dy_post(dy_elems * 4);
    dw.upload(hw.data(), hw.size());
    dx.upload(hx.data(), hx.size() * 4);
    K::native_gemm_quantize_q8_1(dx.as<float>(), dq.p, ni, nt, s);

    // 2. Grouped uncached capture deferral fixture (ce=24 > 8, group size 24 >= 16, supported Q3 pair (22, 21))
    const int n_embd = 256, n_ff = 256, cap_entries = 24;
    const K::NativeExpertLayout L = K::native_expert_layout(22, 21, n_embd, n_ff);
    std::vector<uint8_t> blob(L.bytes, 0);
    const auto w_gu = make_synthetic_weights(22, n_embd, 2 * n_ff, 103u);
    const auto w_d = make_synthetic_weights(21, n_ff, n_embd, 104u);
    std::memcpy(blob.data(), w_gu.data(), w_gu.size());
    std::memcpy(blob.data() + L.down_off, w_d.data(), w_d.size());
    DevBuf dblob(blob.size());
    dblob.upload(blob.data(), blob.size());
    const unsigned long long ptr0 = reinterpret_cast<unsigned long long>(dblob.p);
    const int32_t starts[2] = {0, cap_entries};
    const int32_t ng = 1;
    std::vector<int32_t> tok(static_cast<size_t>(cap_entries)), dst(static_cast<size_t>(cap_entries));
    for (int i = 0; i < cap_entries; ++i) {
        tok[size_t(i)] = i;
        dst[size_t(i)] = cap_entries - 1 - i;  // non-identity scatter
    }
    DevBuf dptr(8), dstart(8), dng(4), dtok(tok.size() * 4), ddst(dst.size() * 4);
    dptr.upload(&ptr0, 8);
    dstart.upload(starts, 8);
    dng.upload(&ng, 4);
    dtok.upload(tok.data(), dtok.n);
    ddst.upload(dst.data(), ddst.n);
    DevBuf dscr(K::native_expert_scratch_bytes(cap_entries, n_ff));
    const size_t dout_elems = size_t(cap_entries) * size_t(n_embd);
    DevBuf dout_cold(dout_elems * 4), dout_ref(dout_elems * 4), dout_post(dout_elems * 4);

    // Compute DP4A references via explicit-OFF / _mmvq (neither populates the probe cache).
    ck(cudaMemsetAsync(dy_ref.p, 0xFF, dy_ref.n, s), "sentinel dense ref");
    ck(cudaMemsetAsync(dscr.p, 0, dscr.n, s), "zero ref scr");
    ck(cudaMemsetAsync(dout_ref.p, 0xFF, dout_ref.n, s), "sentinel grouped ref");
    K::native_gemm_q8_1_dispatch(8, dw.p, dq.p, dy_ref.as<float>(), ni, no, nt, s, false);
    K::native_expert_grouped_mmvq(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                  ddst.as<int32_t>(), dtok.as<int32_t>(), 1, cap_entries, dq.p, dscr.p,
                                  dout_ref.as<float>(), s);
    ck(cudaStreamSynchronize(s), "sync capture refs");

    // Cold capture: device `dev` has NEVER been probed yet. Capture dense & grouped separately so
    // each graph's recorded kernel function pointers can be compared against post-capture warm graphs.
    GraphGuard g_cold_dense, g_cold_grouped;
    const auto cold_dense_funcs = capture_kernel_funcs(
        s, [&]() { K::native_gemm_q8_1(8, dw.p, dq.p, dy_cold.as<float>(), ni, no, nt, s); }, &g_cold_dense);
    const auto cold_grouped_funcs = capture_kernel_funcs(
        s,
        [&]() {
            K::native_expert_grouped(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                     ddst.as<int32_t>(), dtok.as<int32_t>(), 1, cap_entries, dq.p, dscr.p,
                                     dout_cold.as<float>(), s);
        },
        &g_cold_grouped);
    if (cold_dense_funcs.empty() || cold_grouped_funcs.empty()) {
        throw std::runtime_error("cold capture recorded no kernel nodes");
    }

    // Instantiate & replay both cold graphs; verify replay output matches DP4A bitwise.
    GraphExecGuard exec_dense, exec_grouped;
    ck(cudaGraphInstantiate(&exec_dense.e, g_cold_dense.g, 0), "cudaGraphInstantiate cold dense");
    ck(cudaGraphInstantiate(&exec_grouped.e, g_cold_grouped.g, 0), "cudaGraphInstantiate cold grouped");
    ck(cudaMemsetAsync(dy_cold.p, 0xFF, dy_cold.n, s), "sentinel cold dense");
    ck(cudaMemsetAsync(dscr.p, 0, dscr.n, s), "zero cold scr");
    ck(cudaMemsetAsync(dout_cold.p, 0xFF, dout_cold.n, s), "sentinel cold grouped");
    ck(cudaGraphLaunch(exec_dense.e, s), "cudaGraphLaunch cold dense");
    ck(cudaGraphLaunch(exec_grouped.e, s), "cudaGraphLaunch cold grouped");
    ck(cudaStreamSynchronize(s), "sync cold replay");

    std::vector<float> h_dy_ref(dy_elems), h_dy_cold(dy_elems), h_dout_ref(dout_elems), h_dout_cold(dout_elems);
    dy_ref.download(h_dy_ref.data(), dy_ref.n);
    dy_cold.download(h_dy_cold.data(), dy_cold.n);
    dout_ref.download(h_dout_ref.data(), dout_ref.n);
    dout_cold.download(h_dout_cold.data(), dout_cold.n);
    const auto cmp_cold_dense = compare_outputs(h_dy_cold, h_dy_ref);
    const auto cmp_cold_grouped = compare_outputs(h_dout_cold, h_dout_ref);
    if (cmp_cold_dense.nonfinite != 0 || cmp_cold_dense.bit_diffs != 0) {
        throw std::runtime_error("cold-captured dense graph replay did not match DP4A bitwise");
    }
    if (cmp_cold_grouped.nonfinite != 0 || cmp_cold_grouped.bit_diffs != 0) {
        throw std::runtime_error("cold-captured grouped graph replay did not match DP4A bitwise");
    }

    // Now outside capture, invoke the LEGACY entrypoints directly (still uncached until these calls).
    // This verifies P5: cold capture did NOT poison the cache and subsequent legacy calls populate
    // and return to Tensor Core on sm_120 (or stay DP4A on non-sm_120 / env_off).
    ck(cudaMemsetAsync(dy_post.p, 0xFF, dy_post.n, s), "sentinel post dense");
    ck(cudaMemsetAsync(dscr.p, 0, dscr.n, s), "zero post scr");
    ck(cudaMemsetAsync(dout_post.p, 0xFF, dout_post.n, s), "sentinel post grouped");
    K::native_gemm_q8_1(8, dw.p, dq.p, dy_post.as<float>(), ni, no, nt, s);
    K::native_expert_grouped(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                             ddst.as<int32_t>(), dtok.as<int32_t>(), 1, cap_entries, dq.p, dscr.p,
                             dout_post.as<float>(), s);
    ck(cudaStreamSynchronize(s), "sync post-capture legacy");

    std::vector<float> h_dy_post(dy_elems), h_dout_post(dout_elems);
    dy_post.download(h_dy_post.data(), dy_post.n);
    dout_post.download(h_dout_post.data(), dout_post.n);
    const auto cmp_post_dense = compare_outputs(h_dy_post, h_dy_ref);
    const auto cmp_post_grouped = compare_outputs(h_dout_post, h_dout_ref);
    if (cmp_post_dense.nonfinite != 0 || (!expect_tc && cmp_post_dense.bit_diffs != 0) ||
        (expect_tc && cmp_post_dense.rel_l2 >= 1e-3)) {
        throw std::runtime_error("post-capture legacy dense output invalid");
    }
    if (cmp_post_grouped.nonfinite != 0 || (!expect_tc && cmp_post_grouped.bit_diffs != 0) ||
        (expect_tc && cmp_post_grouped.rel_l2 >= 2e-3)) {
        throw std::runtime_error("post-capture legacy grouped output invalid");
    }

    // Confirm probe state matches expectation after cold capture + post-capture legacy calls.
    const auto dp = K::native_dense_tensor_core_probe(dev);
    const auto gp = K::native_grouped_tensor_core_probe(dev);
    assert_probe_expectations(dev, prop, env, mode, true, dp, gp, "post_capture");

    // Capture warm legacy graphs now that cache is populated: on sm_120 (expect_tc=true), the recorded
    // kernel function pointers MUST differ from the cold-captured DP4A graphs (proving TC return).
    const auto warm_dense_funcs = capture_kernel_funcs(
        s, [&]() { K::native_gemm_q8_1(8, dw.p, dq.p, dy_post.as<float>(), ni, no, nt, s); });
    const auto warm_grouped_funcs = capture_kernel_funcs(
        s,
        [&]() {
            K::native_expert_grouped(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                     ddst.as<int32_t>(), dtok.as<int32_t>(), 1, cap_entries, dq.p, dscr.p,
                                     dout_post.as<float>(), s);
        });
    if (expect_tc) {
        if (warm_dense_funcs == cold_dense_funcs) {
            throw std::runtime_error("post-capture legacy dense stayed on cold DP4A kernel instead of returning to TC");
        }
        if (warm_grouped_funcs == cold_grouped_funcs) {
            throw std::runtime_error(
                "post-capture legacy grouped stayed on cold DP4A kernel instead of returning to TC");
        }
    } else {
        if (warm_dense_funcs != cold_dense_funcs || warm_grouped_funcs != cold_grouped_funcs) {
            throw std::runtime_error("unexpected kernel switch when expect_tc=0");
        }
    }

    ck(cudaStreamDestroy(s), "cudaStreamDestroy");
    std::printf("CAPTURE device=%d expect_tc=%d cold_replay_dp4a=ok post_capture_switch=%d ok\n",
                dev, int(expect_tc), int(warm_dense_funcs != cold_dense_funcs && warm_grouped_funcs != cold_grouped_funcs));
}

void test_dense_synthetic(int dev, bool quick, ExpectTcMode mode) {
    ck(cudaSetDevice(dev), "cudaSetDevice dense");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties dense");
    const K::NativeInt8TcEnv env = K::read_native_int8_tc_env();
    const auto probe = K::native_dense_tensor_core_probe(dev);
    const bool expect_device_tc = expected_tc_for_device(prop, env, mode, true);
    if (probe.available != expect_device_tc) {
        throw std::runtime_error("dense probe availability mismatch");
    }

    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags dense");

    struct Shape {
        int type;
        int ni;
        int no;
    };
    const std::vector<Shape> shapes = quick
        ? std::vector<Shape>{{8, 96, 35}, {14, 256, 35}, {22, 256, 65}, {23, 256, 35}}
        : std::vector<Shape>{{8, 96, 35}, {8, 512, 65}, {14, 256, 35}, {14, 512, 65},
                             {21, 256, 35}, {22, 256, 35}, {23, 256, 35}};
    const std::vector<int> ts = quick
        ? std::vector<int>{1, 8, 9, 15, 16, 17, 63, 64, 65}
        : std::vector<int>{1, 2, 4, 5, 8, 9, 15, 16, 17, 63, 64, 65};

    bool verified_63_64_65_switch = false;
    uint32_t seed = 1000u;
    for (const auto& sh : shapes) {
        const auto hw = make_synthetic_weights(sh.type, sh.ni, sh.no, seed++);
        DevBuf dw(hw.size());
        dw.upload(hw.data(), hw.size());

        std::vector<const void*> funcs_63, funcs_64_on, funcs_64_off, funcs_65_on;

        for (int nt : ts) {
            const auto hx = make_inputs(size_t(nt) * size_t(sh.ni), seed++);
            DevBuf dx(hx.size() * 4);
            dx.upload(hx.data(), hx.size() * 4);
            DevBuf dq(K::native_gemm_q8_1_bytes(sh.ni, nt));
            K::native_gemm_quantize_q8_1(dx.as<float>(), dq.p, sh.ni, nt, s);

            const size_t y_elems = size_t(nt) * size_t(sh.no);
            DevBuf y_ref(y_elems * 4), y_legacy(y_elems * 4), y_explicit_off(y_elems * 4), y_explicit_on(y_elems * 4);
            ck(cudaMemsetAsync(y_ref.p, 0xFF, y_ref.n, s), "memset ref");
            ck(cudaMemsetAsync(y_legacy.p, 0xFF, y_legacy.n, s), "memset legacy");
            ck(cudaMemsetAsync(y_explicit_off.p, 0xFF, y_explicit_off.n, s), "memset off");
            ck(cudaMemsetAsync(y_explicit_on.p, 0xFF, y_explicit_on.n, s), "memset on");

            // Reference: 8-column MMVQ over the identical Q8_1 bytes.
            for (int c = 0; c < nt; c += 8) {
                const int nc = std::min(8, nt - c);
                K::native_mmvq(sh.type, dw.p,
                               static_cast<const uint8_t*>(dq.p) + size_t(c) * size_t(sh.ni / 32) * 36,
                               y_ref.as<float>() + size_t(c) * size_t(sh.no),
                               sh.ni, sh.no, nc, s);
            }
            K::native_gemm_q8_1(sh.type, dw.p, dq.p, y_legacy.as<float>(), sh.ni, sh.no, nt, s);
            K::native_gemm_q8_1_dispatch(sh.type, dw.p, dq.p, y_explicit_off.as<float>(), sh.ni, sh.no, nt, s, false);
            if (expect_device_tc) {
                K::native_gemm_q8_1_dispatch(sh.type, dw.p, dq.p, y_explicit_on.as<float>(), sh.ni, sh.no, nt, s, true);
            }
            ck(cudaStreamSynchronize(s), "sync dense");

            // Check kernel selection at 63/64/65 boundary on the first shape via CUDA graph node inspection.
            if (!verified_63_64_65_switch && sh.type == 8 && (nt == 63 || nt == 64 || nt == 65)) {
                auto f_leg = capture_kernel_funcs(
                    s, [&]() { K::native_gemm_q8_1(sh.type, dw.p, dq.p, y_legacy.as<float>(), sh.ni, sh.no, nt, s); });
                if (nt == 63) {
                    funcs_63 = std::move(f_leg);
                } else if (nt == 64) {
                    funcs_64_on = std::move(f_leg);
                    funcs_64_off = capture_kernel_funcs(
                        s, [&]() {
                            K::native_gemm_q8_1_dispatch(sh.type, dw.p, dq.p, y_explicit_off.as<float>(), sh.ni, sh.no,
                                                         nt, s, false);
                        });
                } else if (nt == 65) {
                    funcs_65_on = std::move(f_leg);
                }
            }

            std::vector<float> href(y_elems), hleg(y_elems), hoff(y_elems);
            y_ref.download(href.data(), y_ref.n);
            y_legacy.download(hleg.data(), y_legacy.n);
            y_explicit_off.download(hoff.data(), y_explicit_off.n);

            const auto cmp_off = compare_outputs(hoff, href);
            const auto cmp_leg = compare_outputs(hleg, href);
            if (cmp_off.nonfinite != 0 || cmp_off.bit_diffs != 0) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "dense explicit-OFF fallback did not match MMVQ bitwise "
                              "(type=%d K=%d M=%d T=%d nonfinite=%zu bit_diffs=%zu rel=%.3e max_abs=%.3e)",
                              sh.type, sh.ni, sh.no, nt, cmp_off.nonfinite, cmp_off.bit_diffs,
                              cmp_off.rel_l2, cmp_off.max_abs);
                throw std::runtime_error(msg);
            }
            const bool expect_tc = K::native_gemm_use_tensor_core(nt, expect_device_tc);
            if (cmp_leg.nonfinite != 0 || (!expect_tc && cmp_leg.bit_diffs != 0) ||
                (expect_tc && cmp_leg.rel_l2 >= 1e-3)) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "dense mismatch type=%d K=%d M=%d T=%d tc=%d nonfinite=%zu bit_diffs=%zu rel=%.3e",
                              sh.type, sh.ni, sh.no, nt, int(expect_tc), cmp_leg.nonfinite, cmp_leg.bit_diffs,
                              cmp_leg.rel_l2);
                throw std::runtime_error(msg);
            }
            if (expect_device_tc) {
                std::vector<float> hon(y_elems);
                y_explicit_on.download(hon.data(), y_explicit_on.n);
                const auto cmp_on_leg = compare_outputs(hon, hleg);
                if (cmp_on_leg.nonfinite != 0 || cmp_on_leg.bit_diffs != 0) {
                    throw std::runtime_error("dense resolved-ON did not match legacy bitwise on sm_120");
                }
            }
        }

        if (!verified_63_64_65_switch && sh.type == 8) {
            if (funcs_63.empty() || funcs_64_on.empty() || funcs_64_off.empty() || funcs_65_on.empty()) {
                throw std::runtime_error("dense 63/64/65 kernel capture failed");
            }
            if (expect_device_tc) {
                // T=63 launches 8-col MMVQ loop (8 kernels); T=64/65 launch a single MMA kernel.
                if (funcs_64_on == funcs_64_off || funcs_64_on.size() != 1 || funcs_65_on.size() != 1 ||
                    funcs_63.size() <= 1) {
                    throw std::runtime_error("dense 63/64/65 did not select MMA kernel on sm_120");
                }
            } else {
                if (funcs_64_on != funcs_64_off) {
                    throw std::runtime_error("dense T=64 legacy diverged from explicit-OFF when expect_tc=0");
                }
            }
            verified_63_64_65_switch = true;
        }
    }

    // Smoke-check K-quant MMVQ formats (Q3_K=11, Q4_K=12, Q5_K=13) on this device.
    for (int ty : {11, 12, 13}) {
        const int ni = 256, no = 35, nt = 8;
        const auto hw = make_synthetic_weights(ty, ni, no, seed++);
        const auto hx = make_inputs(size_t(nt) * size_t(ni), seed++);
        DevBuf dw(hw.size()), dx(hx.size() * 4), dq(K::native_q8_1_bytes(ni, nt)), dy(size_t(nt) * size_t(no) * 4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        ck(cudaMemsetAsync(dy.p, 0xFF, dy.n, s), "memset kquant");
        K::native_quantize_q8_1(dx.as<float>(), dq.p, ni, nt, s);
        K::native_mmvq(ty, dw.p, dq.p, dy.as<float>(), ni, no, nt, s);
        ck(cudaStreamSynchronize(s), "sync kquant");
        std::vector<float> hy(size_t(nt) * size_t(no));
        dy.download(hy.data(), dy.n);
        for (float v : hy) {
            if (!std::isfinite(v)) throw std::runtime_error("non-finite K-quant MMVQ output");
        }
    }

    ck(cudaStreamDestroy(s), "cudaStreamDestroy dense");
    std::printf("DENSE_SYNTHETIC device=%d tc=%d boundary_63_64_65=ok ok\n", dev, int(expect_device_tc));
}

void verify_canary_tail(const DevBuf& buf, size_t active_floats, int extra_cap_entries, int n_embd,
                        const char* arm_name) {
    if (extra_cap_entries <= 0) return;
    const size_t tail_bytes = size_t(extra_cap_entries) * size_t(n_embd) * 4;
    std::vector<uint8_t> tail(tail_bytes);
    ck(cudaMemcpy(tail.data(), static_cast<const uint8_t*>(buf.p) + active_floats * 4,
                  tail_bytes, cudaMemcpyDeviceToHost),
       "download canary tail");
    for (uint8_t b : tail) {
        if (b != 0xFFu) {
            throw std::runtime_error(std::string("grouped canary tail overwritten in ") + arm_name);
        }
    }
}

void run_grouped_case(int dev, int gu_type, int d_type, const std::vector<int>& group_sizes,
                      int extra_cap_entries, uint32_t seed, cudaStream_t s, bool tc_available,
                      bool verify_launch_path) {
    const int n_embd = 256;
    const int n_ff = 256;
    K::NativeExpertLayout L = K::native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.clamp = 7.0f;

    const int ng = int(group_sizes.size());
    int total_entries = 0;
    int max_group = 0;
    for (int sz : group_sizes) {
        total_entries += sz;
        max_group = std::max(max_group, sz);
    }
    const int n_tok = std::max(max_group, 1);
    const int cap_entries = total_entries + extra_cap_entries;

    // Build synthetic expert blobs: [gate (n_ff x n_embd) | up (n_ff x n_embd) | down (n_embd x n_ff)].
    std::vector<uint8_t> blobs(size_t(ng) * L.bytes);
    for (int g = 0; g < ng; ++g) {
        const auto w_gu = make_synthetic_weights(gu_type, n_embd, 2 * n_ff, seed + uint32_t(g * 3 + 1));
        const auto w_d = make_synthetic_weights(d_type, n_ff, n_embd, seed + uint32_t(g * 3 + 2));
        uint8_t* dst_p = blobs.data() + size_t(g) * L.bytes;
        std::memcpy(dst_p, w_gu.data(), w_gu.size());
        std::memcpy(dst_p + L.down_off, w_d.data(), w_d.size());
    }
    DevBuf dblobs(blobs.size());
    dblobs.upload(blobs.data(), blobs.size());

    // Deterministic non-identity scatter permutation across active entries [0, total_entries).
    std::vector<int32_t> perm(static_cast<size_t>(total_entries));
    for (int i = 0; i < total_entries; ++i) perm[size_t(i)] = i;
    std::mt19937 perm_rng(seed + 777u);
    std::shuffle(perm.begin(), perm.end(), perm_rng);

    std::vector<unsigned long long> ptrs(static_cast<size_t>(ng));
    std::vector<int32_t> starts(static_cast<size_t>(ng + 1), 0);
    std::vector<int32_t> tok, dst;
    tok.reserve(size_t(total_entries));
    dst.reserve(size_t(total_entries));
    for (int g = 0; g < ng; ++g) {
        ptrs[size_t(g)] = reinterpret_cast<unsigned long long>(dblobs.p) + uint64_t(g) * L.bytes;
        for (int k = 0; k < group_sizes[size_t(g)]; ++k) {
            tok.push_back(k % n_tok);
            dst.push_back(perm[dst.size()]);
        }
        starts[size_t(g + 1)] = int32_t(tok.size());
    }

    const auto hx = make_inputs(size_t(n_tok) * size_t(n_embd), seed + 999u);
    DevBuf dx(hx.size() * 4);
    dx.upload(hx.data(), hx.size() * 4);
    DevBuf dxq(size_t(n_tok) * size_t(n_embd / 32) * 36);
    K::quantize_q8_1_rows(dx.as<float>(), n_tok, n_embd, dxq.p, s);

    DevBuf dptr(ptrs.size() * 8), dstart(starts.size() * 4), dng(4);
    DevBuf dtok(tok.size() * 4), ddst(dst.size() * 4);
    dptr.upload(ptrs.data(), dptr.n);
    dstart.upload(starts.data(), dstart.n);
    dng.upload(&ng, 4);
    dtok.upload(tok.data(), dtok.n);
    ddst.upload(dst.data(), ddst.n);

    const size_t scr_bytes = K::native_expert_scratch_bytes(cap_entries, n_ff);
    DevBuf dscr(scr_bytes);
    const size_t out_bytes = size_t(cap_entries) * size_t(n_embd) * 4;
    DevBuf out_mmvq(out_bytes), out_legacy(out_bytes), out_explicit_off(out_bytes), out_explicit_on(out_bytes);

    ck(cudaMemsetAsync(dscr.p, 0, scr_bytes, s), "zero scr mmvq");
    ck(cudaMemsetAsync(out_mmvq.p, 0xFF, out_bytes, s), "sentinel mmvq");
    K::native_expert_grouped_mmvq(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                  ddst.as<int32_t>(), dtok.as<int32_t>(), ng, cap_entries, dxq.p, dscr.p,
                                  out_mmvq.as<float>(), s);

    ck(cudaMemsetAsync(dscr.p, 0, scr_bytes, s), "zero scr legacy");
    ck(cudaMemsetAsync(out_legacy.p, 0xFF, out_bytes, s), "sentinel legacy");
    K::native_expert_grouped(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                             ddst.as<int32_t>(), dtok.as<int32_t>(), ng, cap_entries, dxq.p, dscr.p,
                             out_legacy.as<float>(), s);

    ck(cudaMemsetAsync(dscr.p, 0, scr_bytes, s), "zero scr off");
    ck(cudaMemsetAsync(out_explicit_off.p, 0xFF, out_bytes, s), "sentinel off");
    K::native_expert_grouped_dispatch(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                      ddst.as<int32_t>(), dtok.as<int32_t>(), ng, cap_entries, dxq.p, dscr.p,
                                      out_explicit_off.as<float>(), s, false);

    if (tc_available) {
        ck(cudaMemsetAsync(dscr.p, 0, scr_bytes, s), "zero scr on");
        ck(cudaMemsetAsync(out_explicit_on.p, 0xFF, out_bytes, s), "sentinel on");
        K::native_expert_grouped_dispatch(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                          ddst.as<int32_t>(), dtok.as<int32_t>(), ng, cap_entries, dxq.p, dscr.p,
                                          out_explicit_on.as<float>(), s, true);
    }
    ck(cudaStreamSynchronize(s), "sync grouped");

    if (verify_launch_path) {
        const auto f_off = capture_kernel_funcs(s, [&]() {
            K::native_expert_grouped_dispatch(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                              ddst.as<int32_t>(), dtok.as<int32_t>(), ng, cap_entries, dxq.p, dscr.p,
                                              out_explicit_off.as<float>(), s, false);
        });
        const auto f_leg = capture_kernel_funcs(s, [&]() {
            K::native_expert_grouped(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(), dng.as<int32_t>(),
                                     ddst.as<int32_t>(), dtok.as<int32_t>(), ng, cap_entries, dxq.p, dscr.p,
                                     out_legacy.as<float>(), s);
        });
        const bool expect_launch_tc = K::native_expert_grouped_use_tensor_core(gu_type, d_type, cap_entries, tc_available);
        if (expect_launch_tc) {
            const auto f_on = capture_kernel_funcs(s, [&]() {
                K::native_expert_grouped_dispatch(L, dptr.as<unsigned long long>(), dstart.as<int32_t>(),
                                                  dng.as<int32_t>(), ddst.as<int32_t>(), dtok.as<int32_t>(), ng,
                                                  cap_entries, dxq.p, dscr.p, out_explicit_on.as<float>(), s, true);
            });
            if (f_on == f_off || f_leg != f_on) {
                throw std::runtime_error("grouped TC launch path did not select <true> template kernels");
            }
        } else if (f_leg != f_off) {
            throw std::runtime_error("grouped non-TC launch path diverged from explicit-OFF");
        }
    }

    const size_t active_floats = size_t(total_entries) * size_t(n_embd);
    std::vector<float> href(active_floats), hleg(active_floats), hoff(active_floats);
    out_mmvq.download(href.data(), active_floats * 4);
    out_legacy.download(hleg.data(), active_floats * 4);
    out_explicit_off.download(hoff.data(), active_floats * 4);

    // Verify canary tail on ALL arms.
    verify_canary_tail(out_mmvq, active_floats, extra_cap_entries, n_embd, "mmvq");
    verify_canary_tail(out_legacy, active_floats, extra_cap_entries, n_embd, "legacy");
    verify_canary_tail(out_explicit_off, active_floats, extra_cap_entries, n_embd, "explicit_off");
    if (tc_available) {
        verify_canary_tail(out_explicit_on, active_floats, extra_cap_entries, n_embd, "explicit_on");
    }

    const auto cmp_off = compare_outputs(hoff, href);
    if (cmp_off.nonfinite != 0 || cmp_off.bit_diffs != 0) {
        throw std::runtime_error("grouped explicit-OFF did not match native_expert_grouped_mmvq bitwise");
    }

    if (tc_available) {
        std::vector<float> hon(active_floats);
        out_explicit_on.download(hon.data(), active_floats * 4);
        const auto cmp_on_leg = compare_outputs(hon, hleg);
        if (cmp_on_leg.nonfinite != 0 || cmp_on_leg.bit_diffs != 0) {
            throw std::runtime_error("grouped resolved-ON did not match legacy bitwise on sm_120");
        }
    }

    // Per-group output verification: groups with size < 16 must match DP4A bitwise even when
    // the <true> launch path is active; groups with size >= 16 must match within 2e-3 rel_l2 (or bitwise if !tc).
    const bool tc_launch = K::native_expert_grouped_use_tensor_core(gu_type, d_type, cap_entries, tc_available);
    for (int g = 0; g < ng; ++g) {
        const int g_begin = starts[size_t(g)];
        const int g_end = starts[size_t(g + 1)];
        const int g_sz = g_end - g_begin;
        std::vector<float> g_ref(size_t(g_sz) * size_t(n_embd));
        std::vector<float> g_leg(size_t(g_sz) * size_t(n_embd));
        for (int idx = 0; idx < g_sz; ++idx) {
            const int32_t out_row = dst[size_t(g_begin + idx)];
            std::memcpy(g_ref.data() + size_t(idx) * size_t(n_embd),
                        href.data() + size_t(out_row) * size_t(n_embd), size_t(n_embd) * 4);
            std::memcpy(g_leg.data() + size_t(idx) * size_t(n_embd),
                        hleg.data() + size_t(out_row) * size_t(n_embd), size_t(n_embd) * 4);
        }
        const auto cmp_g = compare_outputs(g_leg, g_ref);
        const bool expect_group_tc = tc_launch && g_sz >= 16;
        if (cmp_g.nonfinite != 0 || (!expect_group_tc && cmp_g.bit_diffs != 0) ||
            (expect_group_tc && cmp_g.rel_l2 >= 2e-3)) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "grouped mismatch dev=%d gu=%d d=%d group=%d sz=%d cap=%d tc=%d nonfinite=%zu bits=%zu rel=%.3e",
                          dev, gu_type, d_type, g, g_sz, cap_entries, int(expect_group_tc),
                          cmp_g.nonfinite, cmp_g.bit_diffs, cmp_g.rel_l2);
            throw std::runtime_error(msg);
        }
    }
}

void test_grouped_synthetic(int dev, bool quick, ExpectTcMode mode) {
    ck(cudaSetDevice(dev), "cudaSetDevice grouped");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties grouped");
    const K::NativeInt8TcEnv env = K::read_native_int8_tc_env();
    const auto probe = K::native_grouped_tensor_core_probe(dev);
    const bool expect_device_tc = expected_tc_for_device(prop, env, mode, true);
    if (probe.available != expect_device_tc) {
        throw std::runtime_error("grouped probe availability mismatch");
    }

    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags grouped");

    const std::vector<std::pair<int, int>> pairs = quick
        ? std::vector<std::pair<int, int>>{{22, 21}, {16, 18}, {16, 23}}
        : std::vector<std::pair<int, int>>{{22, 21}, {21, 21}, {22, 23}, {21, 23}, {16, 18}, {16, 23}};

    uint32_t seed = 5000u;
    for (size_t i = 0; i < pairs.size(); ++i) {
        const auto [gu, d] = pairs[i];
        const bool check_launch = (i == 0);
        // Exact threshold boundaries: 15, 16, 17, plus mixed group sizes with extra capacity.
        run_grouped_case(dev, gu, d, {15}, 5, seed++, s, expect_device_tc, check_launch);
        run_grouped_case(dev, gu, d, {16}, 5, seed++, s, expect_device_tc, check_launch);
        run_grouped_case(dev, gu, d, {17}, 5, seed++, s, expect_device_tc, check_launch);
        run_grouped_case(dev, gu, d, {1, 4, 8, 15, 16, 17, 24}, 17, seed++, s, expect_device_tc, check_launch);
    }

    ck(cudaStreamDestroy(s), "cudaStreamDestroy grouped");
    std::printf("GROUPED_SYNTHETIC device=%d tc=%d boundary_15_16_17=ok ok\n", dev, int(expect_device_tc));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int device = -1;
        bool quick = false;
        ExpectTcMode expect_tc_mode = ExpectTcMode::Auto;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--device" && i + 1 < argc) {
                device = std::atoi(argv[++i]);
            } else if (a == "--expect-tc" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "auto") expect_tc_mode = ExpectTcMode::Auto;
                else if (v == "0") expect_tc_mode = ExpectTcMode::ForceOff;
                else if (v == "1") expect_tc_mode = ExpectTcMode::ForceOn;
                else throw std::invalid_argument("invalid --expect-tc value (expected auto|0|1): " + v);
            } else if (a == "--quick") {
                quick = true;
            } else if (a == "--help" || a == "-h") {
                std::printf("strata-glm-native-dispatch-test [--device N] [--expect-tc auto|0|1] [--quick]\n");
                return 0;
            } else {
                throw std::invalid_argument("unknown argument: " + a);
            }
        }

        int count = 0;
        ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count <= 0) throw std::runtime_error("no CUDA devices available");
        if (device < 0) device = 0;
        if (device >= count) throw std::invalid_argument("device index out of range");

        // Run capture safety BEFORE any probe on `device` so uncached capture deferral (P5)
        // is exercised, replayed, and verified not to poison subsequent legacy TC calls.
        test_capture_safety(device, expect_tc_mode);
        test_probe_all_devices(device, expect_tc_mode);
        test_dense_synthetic(device, quick, expect_tc_mode);
        test_grouped_synthetic(device, quick, expect_tc_mode);

        std::printf("strata-glm-native-dispatch-test: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-glm-native-dispatch-test: FAIL: %s\n", e.what());
        return 1;
    }
}
