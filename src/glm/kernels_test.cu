// src/glm/kernels_test.cu - parity of the GLM decode kernels (include/strata/glm/kernels.hpp).
//
//   strata-glm-kernels-test <oracle dump dir> <test weights dir>
//     dump dir:    /path/to/dumps/run1              (design/oracle.md)
//     weights dir: /path/to/testw                   (ref/glm/export_test_weights.py)
//
// Oracle parity (the CPU oracle's own intermediates as inputs and expected outputs):
//   hc_pre + hc_post  - every layer, the one-token steps: U vs hc_attn_pre / hc_ffn_pre, the streams vs
//                       hc_attn_post / l_out;
//   router            - every MoE layer and step: the selected set must be identical, weights close;
//   kda_recurrence    - every KDA layer: the 21-token prompt as one call from a zero state, then 1-token calls;
//                       kda_recurrence_reg on the same calls must give the same o and state bytes.
// Formula parity (random inputs vs a plain CPU loop in this file): kda_conv, kda_gates, kda_out_gate, swiglu_clamp,
// rms_norm, hc_mean.
//
// Uses the GPU the CUDA runtime picks first unless STRATA_GLM_TEST_DEVICE names another.  Exit code 0 = pass.
#include "strata/glm/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::glm;

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(2); }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Dump {
    std::string dir;
    std::map<std::pair<int, std::string>, std::string> file;
    explicit Dump(const std::string& d) : dir(d) {
        std::ifstream f(d + "/index.tsv");
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string step, name, dt, n0, n1, n2, n3, fn;
            std::getline(ss, step, '\t'); std::getline(ss, name, '\t'); std::getline(ss, dt, '\t');
            std::getline(ss, n0, '\t'); std::getline(ss, n1, '\t'); std::getline(ss, n2, '\t');
            std::getline(ss, n3, '\t'); std::getline(ss, fn, '\t');
            file[{std::stoi(step), name}] = fn;
        }
    }
    bool has(int s, const std::string& n) const { return file.count({s, n}) != 0; }
    template <class T> std::vector<T> get(int s, const std::string& n) const {
        auto it = file.find({s, n});
        if (it == file.end()) { std::fprintf(stderr, "dump has no %d %s\n", s, n.c_str()); std::exit(2); }
        auto raw = read_file(dir + "/" + it->second);
        std::vector<T> v(raw.size() / sizeof(T));
        std::memcpy(v.data(), raw.data(), raw.size());
        return v;
    }
};

template <class T> std::vector<T> weight(const std::string& dir, const std::string& name) {
    auto raw = read_file(dir + "/" + name + ".bin");
    std::vector<T> v(raw.size() / sizeof(T));
    std::memcpy(v.data(), raw.data(), raw.size());
    return v;
}

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

/// max |a-b| / max |b|
double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 1e-30;
    for (size_t i = 0; i < b.size(); ++i) { d = std::max(d, (double) std::fabs(a[i] - b[i])); m = std::max(m, (double) std::fabs(b[i])); }
    return d / m;
}

struct Worst {
    std::map<std::string, double> v;
    void note(const std::string& k, double e) { v[k] = std::max(v[k], e); }
};

std::string L(const char* n, int il) { return std::string(n) + "-" + std::to_string(il); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <dump dir> <test weights dir>\n", argv[0]); return 2; }
    const char* dev_env = std::getenv("STRATA_GLM_TEST_DEVICE");
    if (dev_env) CK(cudaSetDevice(std::atoi(dev_env)));
    int dev = 0; CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

    Dump dump(argv[1]);
    const std::string wdir = argv[2];
    const Eps eps;
    Worst worst;
    const int n_layer = 45, steps = 4;
    int ids_ok = 0, ids_total = 0;

    float *dX, *dU, *dPost, *dComb, *dOut, *dY, *dLog, *dW8;
    int32_t* dIds;
    CK(cudaMalloc(&dX, kHc * kEmbd * sizeof(float)));  CK(cudaMalloc(&dU, kEmbd * sizeof(float)));
    CK(cudaMalloc(&dPost, kHc * sizeof(float)));       CK(cudaMalloc(&dComb, kHc * kHc * sizeof(float)));
    CK(cudaMalloc(&dOut, kHc * kEmbd * sizeof(float))); CK(cudaMalloc(&dY, kEmbd * sizeof(float)));
    CK(cudaMalloc(&dLog, kExperts * sizeof(float)));   CK(cudaMalloc(&dW8, kExpertsUsed * sizeof(float)));
    CK(cudaMalloc(&dIds, kExpertsUsed * sizeof(int32_t)));
    float* dHcScratch = nullptr;
    CK(cudaMalloc(&dHcScratch, hc_pre_scratch_floats() * sizeof(float)));

    // ---- mHC and router against the oracle ----
    for (int il = 0; il < n_layer; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        uint16_t* fa = up(weight<uint16_t>(wdir, b + "hc_attn_fn.weight"));
        float* sa = up(weight<float>(wdir, b + "hc_attn_scale.weight"));
        float* ba = up(weight<float>(wdir, b + "hc_attn_base.weight"));
        uint16_t* ff = up(weight<uint16_t>(wdir, b + "hc_ffn_fn.weight"));
        float* sf = up(weight<float>(wdir, b + "hc_ffn_scale.weight"));
        float* bf = up(weight<float>(wdir, b + "hc_ffn_base.weight"));
        float *wr = nullptr, *br = nullptr;
        if (il >= 3) { wr = up(weight<float>(wdir, b + "ffn_gate_inp.weight")); br = up(weight<float>(wdir, b + "exp_probs_b.bias")); }

        for (int s = 1; s <= steps; ++s) {
            std::vector<float> X;
            if (il == 0) {
                auto e = dump.get<float>(s, "inp_embd");
                for (int h = 0; h < kHc; ++h) X.insert(X.end(), e.begin(), e.end());
            } else {
                X = dump.get<float>(s, L("l_out", il - 1));
            }
            CK(cudaMemcpy(dX, X.data(), X.size() * 4, cudaMemcpyHostToDevice));
            hc_pre(dX, fa, sa, ba, dU, dPost, dComb, 1, eps, nullptr, dHcScratch);       // split path (decode)
            worst.note("hc_attn_pre", rel(down(dU, kEmbd), dump.get<float>(s, L("hc_attn_pre", il))));
            hc_pre(dX, fa, sa, ba, dU, dPost, dComb, 1, eps, nullptr);                   // one block per token
            worst.note("hc_attn_pre(1 block)", rel(down(dU, kEmbd), dump.get<float>(s, L("hc_attn_pre", il))));
            hc_pre(dX, fa, sa, ba, dU, dPost, dComb, 1, eps, nullptr, dHcScratch);
            auto Y = dump.has(s, L("kda_out", il)) ? dump.get<float>(s, L("kda_out", il)) : dump.get<float>(s, L("attn_out", il));
            CK(cudaMemcpy(dY, Y.data(), Y.size() * 4, cudaMemcpyHostToDevice));
            hc_post(dY, dX, dPost, dComb, dOut, 1, nullptr);
            worst.note("hc_attn_post", rel(down(dOut, kHc * kEmbd), dump.get<float>(s, L("hc_attn_post", il))));

            auto Xa = dump.get<float>(s, L("hc_attn_post", il));
            CK(cudaMemcpy(dX, Xa.data(), Xa.size() * 4, cudaMemcpyHostToDevice));
            hc_pre(dX, ff, sf, bf, dU, dPost, dComb, 1, eps, nullptr, dHcScratch);
            worst.note("hc_ffn_pre", rel(down(dU, kEmbd), dump.get<float>(s, L("hc_ffn_pre", il))));
            auto F = dump.get<float>(s, L("ffn_out", il));
            CK(cudaMemcpy(dY, F.data(), F.size() * 4, cudaMemcpyHostToDevice));
            hc_post(dY, dX, dPost, dComb, dOut, 1, nullptr);
            worst.note("l_out", rel(down(dOut, kHc * kEmbd), dump.get<float>(s, L("l_out", il))));

            if (il >= 3) {
                auto Un = dump.get<float>(s, L("ffn_norm", il));
                CK(cudaMemcpy(dU, Un.data(), Un.size() * 4, cudaMemcpyHostToDevice));
                router(dU, wr, br, dLog, dIds, dW8, 1, 2.5f, nullptr);
                worst.note("router_logits", rel(down(dLog, kExperts), dump.get<float>(s, L("ffn_moe_logits", il))));
                auto ids = down(dIds, kExpertsUsed);
                auto w = down(dW8, kExpertsUsed);
                auto ref_ids = dump.get<int32_t>(s, L("ffn_moe_topk", il));
                auto ref_w = dump.get<float>(s, L("ffn_moe_weights_scaled", il));
                ++ids_total;
                if (std::set<int32_t>(ids.begin(), ids.end()) == std::set<int32_t>(ref_ids.begin(), ref_ids.end())) {
                    ++ids_ok;
                    std::vector<float> mine(kExpertsUsed);
                    for (int r = 0; r < kExpertsUsed; ++r)
                        mine[r] = w[std::find(ids.begin(), ids.end(), ref_ids[r]) - ids.begin()];
                    worst.note("router_weights", rel(mine, ref_w));
                }
            }
        }
        cudaFree(fa); cudaFree(sa); cudaFree(ba); cudaFree(ff); cudaFree(sf); cudaFree(bf);
        if (wr) { cudaFree(wr); cudaFree(br); }
    }

    // ---- KDA recurrence against the oracle: the prompt as one call, then one token per call ----
    // kda_recurrence_reg (the engine's default) on its own state: o and the state must equal kda_recurrence's bytes
    float *dS, *dq, *dk, *dv, *dg, *db, *dO, *dS2, *dO2;
    const size_t maxT = 64, row = (size_t) kKdaHeads * kKdaDim;
    int kda_reg_calls = 0, kda_reg_differ = 0;
    CK(cudaMalloc(&dS, row * kKdaDim * 4));
    CK(cudaMalloc(&dS2, row * kKdaDim * 4));
    for (float** p : {&dq, &dk, &dv, &dg, &dO, &dO2}) CK(cudaMalloc(p, maxT * row * 4));
    CK(cudaMalloc(&db, maxT * kKdaHeads * 4));
    for (int il = 0; il < n_layer; ++il) {
        if (!dump.has(0, L("kda_scan_out", il))) continue;
        CK(cudaMemset(dS, 0, row * kKdaDim * 4));
        CK(cudaMemset(dS2, 0, row * kKdaDim * 4));
        for (int s = 0; s <= steps; ++s) {
            auto q = dump.get<float>(s, L("kda_q_conv", il)), k = dump.get<float>(s, L("kda_k_conv", il));
            auto v = dump.get<float>(s, L("kda_v_conv", il)), g = dump.get<float>(s, L("kda_g1", il));
            auto be = dump.get<float>(s, L("kda_beta", il));
            const int T = (int) (q.size() / row);
            CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(db, be.data(), be.size() * 4, cudaMemcpyHostToDevice));
            kda_recurrence(dS, dq, dk, dv, dg, db, dO, T, eps.l2, nullptr);
            worst.note(s == 0 ? "kda_scan_out(prompt)" : "kda_scan_out(step)",
                       rel(down(dO, (size_t) T * row), dump.get<float>(s, L("kda_scan_out", il))));
            kda_recurrence_reg(dS2, dq, dk, dv, dg, db, dO2, T, eps.l2, nullptr);
            const auto o1 = down(dO, (size_t) T * row), o2 = down(dO2, (size_t) T * row);
            const auto s1 = down(dS, row * kKdaDim), s2 = down(dS2, row * kKdaDim);
            ++kda_reg_calls;
            if (std::memcmp(o1.data(), o2.data(), o1.size() * 4) || std::memcmp(s1.data(), s2.data(), s1.size() * 4))
                ++kda_reg_differ;
        }
    }
    std::printf("kda_recurrence_reg: o and state bitwise equal to kda_recurrence in %d/%d calls\n",
                kda_reg_calls - kda_reg_differ, kda_reg_calls);

    // ---- formula parity on random inputs ----
    std::mt19937 rng(1234);
    std::normal_distribution<float> N01(0.0f, 1.0f);
    auto rnd = [&](size_t n, float sc = 1.0f) { std::vector<float> v(n); for (auto& x : v) x = N01(rng) * sc; return v; };
    {   // kda_conv: 3 tokens, then 2 tokens continuing the history
        auto w = rnd((size_t) kKdaInner * kConv, 0.5f), hist = rnd((size_t) 3 * kKdaInner), x = rnd((size_t) 5 * kKdaInner);
        std::vector<float> want((size_t) 5 * kKdaInner), H = hist;
        for (int c = 0; c < kKdaInner; ++c) {
            float h0 = H[c], h1 = H[kKdaInner + c], h2 = H[2 * kKdaInner + c];
            for (int t = 0; t < 5; ++t) {
                const float xt = x[(size_t) t * kKdaInner + c];
                const float v = h0 * w[c * 4] + h1 * w[c * 4 + 1] + h2 * w[c * 4 + 2] + xt * w[c * 4 + 3];
                want[(size_t) t * kKdaInner + c] = v / (1.0f + std::exp(-v));
                h0 = h1; h1 = h2; h2 = xt;
            }
        }
        float *dw = up(w), *dh = up(hist), *dx = up(x), *dyc;
        CK(cudaMalloc(&dyc, x.size() * 4));
        kda_conv(dx, dw, dh, dyc, 3, nullptr);
        kda_conv(dx + 3 * kKdaInner, dw, dh, dyc + 3 * kKdaInner, 2, nullptr);
        worst.note("kda_conv", rel(down(dyc, x.size()), want));
        cudaFree(dw); cudaFree(dh); cudaFree(dx); cudaFree(dyc);
    }
    {   // kda_gates, kda_out_gate, swiglu_clamp, rms_norm, hc_mean
        const int T = 3;
        auto z = rnd((size_t) T * kKdaInner), dt = rnd(kKdaInner), A = rnd(kKdaHeads), bl = rnd((size_t) T * kKdaHeads);
        for (auto& a : A) a = -std::fabs(a);
        std::vector<float> wg(z.size()), wb(bl.size());
        for (size_t i = 0; i < z.size(); ++i) {
            const int c = (int) (i % kKdaInner);
            wg[i] = -5.0f / (1.0f + std::exp((z[i] + dt[c]) * A[c / kKdaDim]));
        }
        for (size_t i = 0; i < bl.size(); ++i) wb[i] = 1.0f / (1.0f + std::exp(-bl[i]));
        float *dz = up(z), *ddt = up(dt), *dA = up(A), *dbl = up(bl), *dgo;
        CK(cudaMalloc(&dgo, z.size() * 4));
        kda_gates(dz, ddt, dA, dgo, dbl, T, -5.0f, nullptr);
        worst.note("kda_gates(g)", rel(down(dgo, z.size()), wg));
        worst.note("kda_gates(beta)", rel(down(dbl, bl.size()), wb));

        auto o = rnd(z.size()), g2 = rnd(z.size()), nw = rnd(kKdaDim);
        std::vector<float> wo(o.size());
        for (int r = 0; r < T * kKdaHeads; ++r) {
            double ss = 0; for (int j = 0; j < kKdaDim; ++j) ss += (double) o[r * kKdaDim + j] * o[r * kKdaDim + j];
            const double inv = 1.0 / std::sqrt(ss / kKdaDim + eps.rms);
            for (int j = 0; j < kKdaDim; ++j)
                wo[r * kKdaDim + j] = (float) (o[r * kKdaDim + j] * inv * nw[j] / (1.0 + std::exp(-g2[r * kKdaDim + j])));
        }
        float *dox = up(o), *dg2 = up(g2), *dnw = up(nw), *dyo;
        CK(cudaMalloc(&dyo, o.size() * 4));
        kda_out_gate(dox, dnw, dg2, dyo, T, eps.rms, nullptr);
        worst.note("kda_out_gate", rel(down(dyo, o.size()), wo));

        auto gg = rnd(10000, 8.0f), uu = rnd(10000, 8.0f);
        std::vector<float> wh(gg.size());
        for (size_t i = 0; i < gg.size(); ++i) {
            const float gc = std::min(gg[i], 10.0f), uc = std::min(std::max(uu[i], -10.0f), 10.0f);
            wh[i] = gc / (1.0f + std::exp(-gc)) * uc;
        }
        float *dgg = up(gg), *duu = up(uu), *dhh;
        CK(cudaMalloc(&dhh, gg.size() * 4));
        swiglu_clamp(dgg, duu, dhh, (int64_t) gg.size(), 10.0f, nullptr);
        worst.note("swiglu_clamp", rel(down(dhh, gg.size()), wh));

        auto xr = rnd((size_t) T * kEmbd), gw = rnd(kEmbd);
        std::vector<float> wr(xr.size());
        for (int r = 0; r < T; ++r) {
            double ss = 0; for (int i = 0; i < kEmbd; ++i) ss += (double) xr[r * kEmbd + i] * xr[r * kEmbd + i];
            const double inv = 1.0 / std::sqrt(ss / kEmbd + eps.rms);
            for (int i = 0; i < kEmbd; ++i) wr[r * kEmbd + i] = (float) (xr[r * kEmbd + i] * inv * gw[i]);
        }
        float *dxr = up(xr), *dgw = up(gw), *dyr;
        CK(cudaMalloc(&dyr, xr.size() * 4));
        rms_norm(dxr, dgw, dyr, T, kEmbd, eps.rms, nullptr);
        worst.note("rms_norm", rel(down(dyr, xr.size()), wr));

        auto xs = rnd((size_t) T * kHc * kEmbd);
        std::vector<float> wm((size_t) T * kEmbd);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < kEmbd; ++i) {
                const float* p = &xs[(size_t) t * kHc * kEmbd];
                wm[(size_t) t * kEmbd + i] = (((p[i] + p[kEmbd + i]) + p[2 * kEmbd + i]) + p[3 * kEmbd + i]) * 0.25f;
            }
        float *dxs = up(xs), *dym;
        CK(cudaMalloc(&dym, wm.size() * 4));
        hc_mean(dxs, dym, T, nullptr);
        worst.note("hc_mean", rel(down(dym, wm.size()), wm));
    }
    CK(cudaDeviceSynchronize());

    // ---- verdict ----
    const std::map<std::string, double> limit = {
        {"hc_attn_pre", 1e-4}, {"hc_attn_post", 1e-4}, {"hc_ffn_pre", 1e-4}, {"l_out", 1e-4},
        {"router_logits", 1e-5}, {"router_weights", 1e-5},
        {"kda_scan_out(prompt)", 1e-4}, {"kda_scan_out(step)", 1e-4},
        {"kda_conv", 1e-5}, {"kda_gates(g)", 1e-5}, {"kda_gates(beta)", 1e-5}, {"kda_out_gate", 1e-5},
        {"swiglu_clamp", 1e-5}, {"rms_norm", 1e-5}, {"hc_mean", 1e-6}};
    bool ok = ids_ok == ids_total && kda_reg_calls > 0 && kda_reg_differ == 0;
    std::printf("router: selected expert sets identical in %d/%d (layer, step) pairs\n", ids_ok, ids_total);
    for (auto& [k, v] : worst.v) {
        const double lim = limit.count(k) ? limit.at(k) : 1e-4;
        const bool pass = v <= lim;
        ok = ok && pass;
        std::printf("  %-24s worst rel %.3e  (limit %.0e) %s\n", k.c_str(), v, lim, pass ? "ok" : "FAIL");
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
