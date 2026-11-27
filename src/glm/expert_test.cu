// src/glm/expert_test.cu - parity of the FFN paths (routed experts, shared expert, leading dense FFN) against the
// CPU oracle, with the GLM clamp and the weights exactly as the GGUF stores them.
//
//   strata-glm-expert-test <run1 dump dir> <test weights dir (ffn_index.tsv)> [layers, e.g. 0,3,11,12,44]
//
// Per layer and one-token step: U = ffn_norm (the oracle's), the oracle's selected experts and scaled weights;
// every matrix is read from its shard at the offset in ffn_index.tsv (ref/glm/export_expert_index.py) and run
// through Strata's existing quantized matvecs (iq_mmvq for the i-quants, native_*_mmvq for the K/legacy quants,
// both with Q8_1 activations - the llama.cpp CUDA contract; the CPU oracle uses Q8_K/Q8_0, hence ~1e-3).
//   routed : sum over slots of w * down(swiglu_clamp(gate U, up U))   vs ffn_moe_out
//   shared : down_shexp(swiglu_clamp(...))                             vs ffn_shexp
//   dense  : layers 0-2, ffn_down(swiglu_clamp(...))                   vs ffn_out
#include "strata/glm/kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/artifact/dequant.hpp"

#include <cuda_fp16.h>
#include "test_util.hpp"

#include <cstdio>

using namespace strata::glm;
using namespace strata::glm::test;
namespace K = strata::kernels;

namespace {

struct Mat { int type; int64_t ne0, ne1, ne2; std::string shard; uint64_t off, slice; };

std::map<std::string, Mat> load_index(const std::string& path) {
    std::map<std::string, Mat> m;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string c[9];
        for (auto& x : c) std::getline(ss, x, '\t');
        m[c[0]] = Mat{std::stoi(c[1]), std::stoll(c[3]), std::stoll(c[4]), std::stoll(c[5]), c[6],
                      std::stoull(c[7]), std::stoull(c[8])};
    }
    return m;
}

std::vector<uint8_t> read_slice(const Mat& m, int64_t e) {
    std::ifstream f(m.shard, std::ios::binary);
    f.seekg((std::streamoff) (m.off + (uint64_t) e * m.slice));
    std::vector<uint8_t> v(m.slice);
    f.read((char*) v.data(), (std::streamsize) v.size());
    if ((uint64_t) f.gcount() != m.slice) { std::fprintf(stderr, "short read %s\n", m.shard.c_str()); std::exit(2); }
    return v;
}

/// y[n_out] = W[n_out][n_in] . x  for any GLM FFN type, x F32 on the device.
void gemv(int type, const void* W, const float* x, float* y, int n_in, int n_out, void* q8, void* s) {
    if (K::iq_supported(type)) {
        K::quantize_q8_1_rows(x, 1, n_in, q8, s);
        K::iq_mmvq(type, W, q8, y, n_in, n_out, 1, s);
        return;
    }
    switch (type) {
        case 14: K::native_q6_k_f32(W, x, q8, y, n_in, n_out, 1, s); break;
        case 8:  K::native_q8_0_f32(W, x, q8, y, n_in, n_out, 1, s); break;
        case 11: K::native_q3_k_f32(W, x, q8, y, n_in, n_out, 1, s); break;
        case 12: K::native_q4_k_f32(W, x, q8, y, n_in, n_out, 1, s); break;
        default: std::fprintf(stderr, "gemv: ggml type %d has no GPU matvec here\n", type); std::exit(2);
    }
}

/// The input a Q8_1 matvec sees: llama.cpp's CUDA quantize_q8_1 (blocks of 32, d = amax/127, q = round(x/d), the
/// dot product uses d as F16) and back, on the host.
std::vector<float> q8_1_round(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (size_t b = 0; b < x.size(); b += 32) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const float d = amax / 127.0f;
        const float dh = __half2float(__float2half_rn(d));
        for (int i = 0; i < 32; ++i) y[b + i] = (amax == 0.0f ? 0.0f : std::roundf(x[b + i] / d)) * dh;
    }
    return y;
}

/// The weight matrix as F32, dequantized independently of the matvec kernels: Strata's host dequantizers for the
/// K / legacy quants, the GPU's element dequantizer for the i-quants.
std::vector<float> dequant(int type, const std::vector<uint8_t>& w, int64_t n) {
    namespace A = strata;
    std::vector<float> out((size_t) n);
    auto blocks = [&](size_t bytes, int per, auto fn) {
        for (int64_t i = 0; i < n / per; ++i) fn(w.data() + (size_t) i * bytes, out.data() + (size_t) i * per);
    };
    switch (type) {
        case 14: blocks(210, 256, A::dequantize_q6_K); break;
        case 8:  blocks(34, 32, A::dequantize_q8_0); break;
        case 11: blocks(110, 256, A::dequantize_q3_K); break;
        case 23: blocks(136, 256, A::dequantize_iq4_xs); break;
        case 21: case 22: {
            uint8_t* dw = up(w);
            float* df = alloc<float>((size_t) n);
            K::iq_dequant_f32(type, dw, n, df, nullptr);
            out = down(df, (size_t) n);
            cudaFree(dw); cudaFree(df);
            break;
        }
        default: std::fprintf(stderr, "dequant: type %d\n", type); std::exit(2);
    }
    return out;
}

std::vector<float> ref_matvec(int type, const std::vector<uint8_t>& w, const std::vector<float>& x, int n_in, int n_out) {
    const auto W = dequant(type, w, (int64_t) n_in * n_out);
    const auto xq = q8_1_round(x);
    std::vector<float> y((size_t) n_out);
    for (int r = 0; r < n_out; ++r) {
        double acc = 0;
        for (int c = 0; c < n_in; ++c) acc += (double) W[(size_t) r * n_in + c] * xq[c];
        y[r] = (float) acc;
    }
    return y;
}

}  // namespace

int main_impl(int argc, char** argv);
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return main_impl(argc, argv); }
    catch (const std::exception& e) { std::fprintf(stderr, "exception: %s\n", e.what()); return 3; }
}
int main_impl(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <run1> <test weights> [layers]\n", argv[0]); return 2; }
    print_device();
    Dump dump(argv[1]);
    auto idx = load_index(std::string(argv[2]) + "/ffn_index.tsv");
    std::vector<int> layers;
    if (argc > 3) { std::stringstream ss(argv[3]); std::string t; while (std::getline(ss, t, ',')) layers.push_back(std::stoi(t)); }
    else for (int i = 0; i < 45; ++i) layers.push_back(i);

    Worst worst;
    const size_t max_slice = 12288ull * 4096 / 256 * 210;            // the largest FFN matrix (dense Q6_K)
    uint8_t *wg = alloc<uint8_t>(max_slice), *wu = alloc<uint8_t>(max_slice), *wdn = alloc<uint8_t>(max_slice);
    float *u = alloc<float>(kEmbd), *g = alloc<float>(12288), *up_ = alloc<float>(12288), *h = alloc<float>(12288);
    float *d = alloc<float>(kEmbd);
    void* q8 = alloc<uint8_t>(K::native_q8_1_bytes(12288, 1) + 4096);
    cudaStream_t st = nullptr;
    GLM_CK(cudaStreamCreate(&st));

    int checked = 0;
    // `check` (every matrix of the first expert of each step, and every shared/dense one): the GPU matvec against
    // (limit 1e-3: -use_fast_math division moves an occasional Q8_1 rounding across .5 - up to 2e-4 measured on
    // the large gate/up inputs, 2e-7 on down; a wrong weight layout or dot product is off by 1e-2 or more)
    // the independently dequantized weight times the Q8_1-rounded input.
    auto ffn = [&](const Mat& G, const Mat& U, const Mat& D, int64_t e, std::vector<float>& out, bool check) {
        auto hg = read_slice(G, e), hu = read_slice(U, e), hd = read_slice(D, e);
        put(wg, hg); put(wu, hu); put(wdn, hd);
        const int n_ff = (int) G.ne1;
        gemv(G.type, wg, u, g, kEmbd, n_ff, q8, st);
        gemv(U.type, wu, u, up_, kEmbd, n_ff, q8, st);
        swiglu_clamp(g, up_, h, n_ff, 10.0f, st);
        gemv(D.type, wdn, h, d, n_ff, kEmbd, q8, st);
        out = down(d, kEmbd);
        if (check) {
            const auto x = down(u, kEmbd), hh = down(h, (size_t) n_ff);
            worst.note("matvec gate (vs dequant)", rel(down(g, (size_t) n_ff), ref_matvec(G.type, hg, x, kEmbd, n_ff)));
            worst.note("matvec up (vs dequant)", rel(down(up_, (size_t) n_ff), ref_matvec(U.type, hu, x, kEmbd, n_ff)));
            worst.note("matvec down (vs dequant)", rel(out, ref_matvec(D.type, hd, hh, n_ff, kEmbd)));
            ++checked;
        }
    };

    for (int il : layers) {
        const std::string b = "blk." + std::to_string(il) + ".";
        for (int s = 1; s <= 4; ++s) {
            put(u, dump.get<float>(s, L("ffn_norm", il)));
            std::vector<float> y;
            if (il < 3) {
                ffn(idx.at(b + "ffn_gate.weight"), idx.at(b + "ffn_up.weight"), idx.at(b + "ffn_down.weight"), 0, y, s == 1);
                worst.note("dense_ffn (vs CPU oracle)", rel(y, dump.get<float>(s, L("ffn_out", il))));
                continue;
            }
            auto ids = dump.get<int32_t>(s, L("ffn_moe_topk", il));
            auto w = dump.get<float>(s, L("ffn_moe_weights_scaled", il));
            std::vector<float> routed(kEmbd, 0.0f);
            for (int r = 0; r < kExpertsUsed; ++r) {
                ffn(idx.at(b + "ffn_gate_exps.weight"), idx.at(b + "ffn_up_exps.weight"), idx.at(b + "ffn_down_exps.weight"), ids[r], y, r == 0);
                for (int i = 0; i < kEmbd; ++i) routed[i] += w[r] * y[i];       // slot order, as the reference sums
            }
            worst.note("routed_experts (vs CPU oracle)", rel(routed, dump.get<float>(s, L("ffn_moe_out", il))));
            ffn(idx.at(b + "ffn_gate_shexp.weight"), idx.at(b + "ffn_up_shexp.weight"), idx.at(b + "ffn_down_shexp.weight"), 0, y, s == 1);
            worst.note("shared_expert (vs CPU oracle)", rel(y, dump.get<float>(s, L("ffn_shexp", il))));
        }
        std::printf("layer %d done\n", il);
        std::fflush(stdout);
    }
    // The CPU oracle rounds these inputs to Q8_K (blocks of 256), the GPU to Q8_1 (blocks of 32): GLM's FFN output
    // moves by 0.5-2% under that rounding alone (ref/glm/ref.py reproduces the oracle to 2e-7 with Q8_K rounding),
    // so the oracle comparison is a sanity bound; the kernels themselves are held to the dequantized reference.
    std::printf("matvecs checked against the dequantized reference: %d FFNs\n", checked);
    const bool ok = worst.report({{"matvec gate (vs dequant)", 1e-3}, {"matvec up (vs dequant)", 1e-3},
                                  {"matvec down (vs dequant)", 1e-4}, {"dense_ffn (vs CPU oracle)", 1e-1},
                                  {"routed_experts (vs CPU oracle)", 1e-1}, {"shared_expert (vs CPU oracle)", 1e-1}});
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
