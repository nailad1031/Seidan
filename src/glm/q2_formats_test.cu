// src/glm/q2_formats_test.cu - GLM53FLASH-87: the formats of the Q2 and huihui files against ggml's dequantizers on
// real tensors of a pack.
//
//   strata-glm-q2-formats-test experts <pack> <layers,..> [--v100] [--no-prompt]
//   strata-glm-q2-formats-test dense <pack> <tensor,..>
//   strata-glm-q2-formats-test embed <pack> [rows]
//   strata-glm-q2-formats-test convert <pack> [<pack holding the same tensors as BF16>]
//
// Every reference is computed on the CPU in double from ggml's own dequantizer (ggml_get_type_traits()->to_float)
// of the weight bytes read from the shards.  Two references per kernel:
//   kernel: the same q8_1 activations the GPU used (read back; x^ = fp16 d * q), so only the kernel's arithmetic
//           (integer sub-block scale truncation, float sum order, the K-quants' min term on the fp16 sum) differs;
//   chain:  the float input, no activation quantization (the end-to-end error a layer sees).
// Errors: rel = max |gpu - ref| / max |ref| over the case, rms = sqrt(sum d^2 / sum ref^2).  One line per case:
//   RESULT {json}
// Picks the sm_120 GPU by capability for the 5090 kernels and the V100 (sm_70) for the V100 tier's kernels.
#include "strata/glm/hit_first.hpp"
#include "strata/glm/model.hpp"
#include "strata/glm/prefill_dense_mmq.hpp"
#include "strata/glm/q8_bf16.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "v100_iq_kernels.hpp"
#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace K = strata::kernels;
namespace V = strata::v100_kernels;
using strata::glm::Model;
using strata::glm::Role;
using strata::glm::Slice;

namespace {
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)

int dev5090 = -1, dev100 = -1;
void find_devices() {
    int n = 0; CK(cudaGetDeviceCount(&n));
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, i));
        if (p.major == 12 && p.minor == 0 && dev5090 < 0) dev5090 = i;
        if (p.major == 7 && p.minor == 0 && std::strstr(p.name, "V100") && dev100 < 0) dev100 = i;
        std::printf("device %d %s sm_%d%d\n", i, p.name, p.major, p.minor);
    }
    if (dev5090 < 0) throw std::runtime_error("no sm_120 GPU");
}

struct Dev {   // one device buffer on the current device
    void* p = nullptr; size_t n = 0;
    explicit Dev(size_t bytes) : n(bytes) { CK(cudaMalloc(&p, std::max<size_t>(bytes, 256))); }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete;
    template<class T> T* as() const { return (T*) p; }
    template<class T> void put(const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    template<class T> std::vector<T> get(size_t count, size_t byte_off = 0) const {
        std::vector<T> v(count); CK(cudaMemcpy(v.data(), (const uint8_t*) p + byte_off, count * sizeof(T), cudaMemcpyDeviceToHost)); return v;
    }
};

struct Reader {
    std::vector<std::ifstream> f;
    explicit Reader(const Model& m) { for (const auto& p : m.shard_paths()) { f.emplace_back(p, std::ios::binary); if (!f.back()) throw std::runtime_error("cannot open shard"); } }
    void read(const Slice& s, uint8_t* dst) {
        auto& h = f.at((size_t) s.shard); h.clear(); h.seekg((std::streamoff) s.offset);
        h.read((char*) dst, (std::streamsize) s.bytes);
        if ((uint64_t) h.gcount() != s.bytes) throw std::runtime_error("short read");
    }
    std::vector<uint8_t> read(const Slice& s) { std::vector<uint8_t> v(s.bytes); read(s, v.data()); return v; }
};

void parallel_for(int n, const std::function<void(int)>& fn) {
    const int threads = std::max(1, std::min<int>(n, (int) std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    std::exception_ptr error;
    std::mutex m;
    for (int t = 0; t < threads; ++t) pool.emplace_back([&] {
        try { for (int i; (i = next++) < n;) fn(i); }
        catch (...) { std::lock_guard<std::mutex> g(m); if (!error) error = std::current_exception(); }
    });
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

std::vector<float> dequant(int type, const uint8_t* w, int64_t n) {
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    if (!tr || !tr->to_float) throw std::runtime_error("ggml has no dequantizer for type " + std::to_string(type));
    std::vector<float> out((size_t) n);
    tr->to_float(w, out.data(), n);
    return out;
}

// q8_1 blocks (fp16 d, fp16 sum, 32 int8) -> x^ = d * q
std::vector<float> q8_1_values(const std::vector<uint8_t>& q, size_t n) {
    std::vector<float> x(n);
    for (size_t b = 0; b < n / 32; ++b) {
        uint16_t dh; std::memcpy(&dh, q.data() + b * 36, 2);
        const float d = strata::fp16_to_fp32(dh);
        const int8_t* qs = (const int8_t*) (q.data() + b * 36 + 4);
        for (int j = 0; j < 32; ++j) x[b * 32 + j] = d * (float) qs[j];
    }
    return x;
}

double dot(const float* w, const float* x, int n) { double s = 0; for (int j = 0; j < n; ++j) s += (double) w[j] * x[j]; return s; }

struct Err {
    double max_abs = 0, max_ref = 0, d2 = 0, r2 = 0; uint64_t n = 0, nonfinite = 0;
    void add(double gpu, double ref) {
        if (!std::isfinite(gpu) || !std::isfinite(ref)) { ++nonfinite; return; }
        const double d = gpu - ref;
        max_abs = std::max(max_abs, std::fabs(d)); max_ref = std::max(max_ref, std::fabs(ref)); d2 += d * d; r2 += ref * ref; ++n;
    }
    void merge(const Err& o) { max_abs = std::max(max_abs, o.max_abs); max_ref = std::max(max_ref, o.max_ref); d2 += o.d2; r2 += o.r2; n += o.n; nonfinite += o.nonfinite; }
    double rel() const { return max_ref > 0 ? max_abs / max_ref : (max_abs == 0 ? 0 : INFINITY); }
    double rms() const { return r2 > 0 ? std::sqrt(d2 / r2) : (d2 == 0 ? 0 : INFINITY); }
    std::string json(const char* key) const {
        char b[320];
        std::snprintf(b, sizeof b, "\"%s\":{\"max_abs\":%.6g,\"max_ref\":%.6g,\"rel\":%.6g,\"rms\":%.6g,\"n\":%llu,\"nonfinite\":%llu}",
                      key, max_abs, max_ref, rel(), rms(), (unsigned long long) n, (unsigned long long) nonfinite);
        return b;
    }
};

// Acceptance contract, also enforced independently on saved RESULT JSON by gates.py.
// IQ2_XXS/IQ2_S and IQ3_XXS use integer sub-block scale truncation. Other
// kernel tolerances allow only float reduction error. Chain includes Q8_1 rounding.
void accept(const Err& e, double rel, double rms, const char* name) {
    if (!e.n || e.nonfinite || !std::isfinite(e.rel()) || !std::isfinite(e.rms()) ||
        e.rel() > rel || e.rms() > rms)
        throw std::runtime_error(std::string("numerical acceptance failed: ") + name + " " + e.json("error"));
}
void exact(uint64_t differ, const char* name) {
    if (differ) throw std::runtime_error(std::string("bitwise acceptance failed: ") + name);
}
void finite_values(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) throw std::runtime_error("nonfinite GPU value");
}

// Independent RNE oracle: choose the closest of adjacent BF16 values using
// double distances, with an explicit even tie. No rounding-bias bit addition.
uint16_t bf16_reference(float x) {
    if (!std::isfinite(x)) throw std::runtime_error("nonfinite BF16 source");
    uint32_t bits; std::memcpy(&bits, &x, 4);
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000);
    const uint16_t lo = uint16_t((bits & 0x7fffffff) >> 16), hi = uint16_t(lo + 1);
    const double a = std::fabs(double(x));
    const double dl = a - double(strata::bf16_to_fp32(lo));
    const double upper = hi == 0x7f80 ? std::ldexp(1.0, 128) : double(strata::bf16_to_fp32(hi));
    const double dh = upper - a;
    return uint16_t(sign | (dl < dh ? lo : dh < dl ? hi : (lo & 1) ? hi : lo));
}
void bf16_edges() {
    uint64_t n = 0;
    for (uint32_t sign : {0u, 0x80000000u}) {
        for (uint32_t mag : {0u, 0x3f808000u, 0x3f818000u, 0x00008000u, 0x00018000u}) {
            const uint32_t bits = sign | mag; float x; std::memcpy(&x, &bits, 4);
            exact(strata::glm::f32_to_bf16_rne(x) != bf16_reference(x), "BF16 signed tie/zero"); ++n;
        }
    }
    for (uint16_t scale : {uint16_t(0), uint16_t(0x8000), uint16_t(1), uint16_t(0x8001),
                           uint16_t(0x3ff), uint16_t(0x83ff), uint16_t(0x3c00), uint16_t(0xbc00)}) {
        uint8_t block[34]{}; std::memcpy(block, &scale, 2);
        for (int j = 0; j < 32; ++j) block[2 + j] = uint8_t(j % 4 == 0 ? -128 : j % 4 == 1 ? 127 : j % 4 == 2 ? -1 : 1);
        uint16_t out[32]; strata::glm::q8_0_to_bf16(block, 32, out);
        for (int j = 0; j < 32; ++j) {
            const float x = strata::fp16_to_fp32(scale) * float(int8_t(block[2 + j]));
            exact(out[j] != bf16_reference(x), "Q8_0 BF16 subnormal/extreme"); ++n;
        }
    }
    std::printf("RESULT {\"test\":\"bf16_edges\",\"values\":%llu,\"differ\":0}\n", (unsigned long long)n);
}

std::vector<float> random_x(size_t n, uint32_t seed, float sigma) {
    std::mt19937 rng(seed); std::normal_distribution<float> d(0, sigma);
    std::vector<float> x(n); for (auto& a : x) a = d(rng); return x;
}

// ------------------------------------------------------------------------------------------------ experts
struct ExpertSet {
    K::NativeExpertLayout L;
    std::vector<int> ids;                    // the loaded experts
    std::vector<uint8_t> blob;               // [ids.size()][L.bytes]
    std::vector<std::vector<float>> wg, wu, wd;
};

struct Routing {                             // the engine's grouping: groups in order of first use
    int T = 0, NE = 0, groups = 0, max_group = 0;
    std::vector<int> ent_expert;             // per entry (grouped order): index into ExpertSet::ids
    std::vector<int32_t> start, dst, tok;
    std::vector<unsigned long long> ptr_index;   // per group: index into ids
};
Routing route(int T, int n_loaded, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int> pick(n_loaded); std::iota(pick.begin(), pick.end(), 0);
    std::vector<int> choice((size_t) T * 8);
    for (int t = 0; t < T; ++t) {
        std::shuffle(pick.begin(), pick.end(), rng);
        if (T <= 4) std::swap(*std::find(pick.begin(), pick.end(), 0), pick[0]);   // decode: expert 0 shared by all tokens
        for (int r = 0; r < 8; ++r) choice[(size_t) t * 8 + r] = pick[(size_t) r];
    }
    Routing R; R.T = T; R.NE = T * 8;
    std::vector<int> gexp; std::vector<std::vector<int>> gent;
    for (int i = 0; i < R.NE; ++i) {
        int g = 0; while (g < (int) gexp.size() && gexp[(size_t) g] != choice[(size_t) i]) ++g;
        if (g == (int) gexp.size()) { gexp.push_back(choice[(size_t) i]); gent.emplace_back(); }
        gent[(size_t) g].push_back(i);
    }
    R.groups = (int) gexp.size();
    R.start.push_back(0);
    for (int g = 0; g < R.groups; ++g) {
        R.ptr_index.push_back((unsigned long long) gexp[(size_t) g]);
        for (int i : gent[(size_t) g]) { R.dst.push_back(i); R.tok.push_back(i / 8); R.ent_expert.push_back(gexp[(size_t) g]); }
        R.start.push_back((int32_t) R.dst.size());
        R.max_group = std::max<int>(R.max_group, (int) gent[(size_t) g].size());
    }
    return R;
}

struct GpuRun { std::vector<float> out, gate, up; std::vector<uint8_t> xq, hq; };

// GLM53FLASH-125: the decode call split into hit_first's phases (H, A[, B]; a random hit / miss per group), each phase
// its own table and scratch slice, one stream: the outputs must equal the one call's bit for bit.
std::vector<float> run_hit_first(const ExpertSet& S, const Routing& R, const std::vector<float>& x, int hf, uint32_t seed) {
    const auto& L = S.L;
    struct Tab { unsigned long long grp_ptr[64]; int32_t grp_start[65]; int32_t ent_dst[64]; int32_t ent_tok[64]; int32_t n_groups; };
    if (R.NE > 64) throw std::runtime_error("hit_first: more than 64 entries");
    Dev blob(S.blob.size()); blob.put(S.blob);
    std::mt19937 rng(seed);
    std::vector<int> hit((size_t) R.groups);
    int misses = 0;
    for (int g = 0; g < R.groups; ++g) { hit[(size_t) g] = rng() % 2 == 0; misses += !hit[(size_t) g]; }
    std::vector<Tab> tab(kHitFirstPhases);
    HitFirstTables<Tab> hft(tab.data(), 8);
    for (int g = 0, rank = 0; g < R.groups; ++g) {
        const unsigned long long ptr = (unsigned long long) blob.p + R.ptr_index[(size_t) g] * L.bytes;
        hft.add(hit_first_phase(hf, hit[(size_t) g] != 0, rank, misses), ptr, R.dst.data() + R.start[(size_t) g],
                R.start[(size_t) g + 1] - R.start[(size_t) g]);
        if (!hit[(size_t) g]) ++rank;
    }
    if (!hft.caps_ok(R.T)) throw std::runtime_error("hit_first: a phase exceeds its capacity");
    Dev dtab(tab.size() * sizeof(Tab)); dtab.put(tab);
    Dev dx(x.size() * 4); dx.put(x);
    Dev xq((size_t) R.T * (L.n_embd / 32) * 36);
    const size_t one = (K::native_expert_scratch_bytes(R.NE, L.n_ff) + 255) / 256 * 256;
    Dev scratch((size_t) kHitFirstPhases * one); CK(cudaMemset(scratch.p, 0, scratch.n));
    Dev out((size_t) R.NE * L.n_embd * 4); CK(cudaMemset(out.p, 0xff, out.n));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    K::quantize_q8_1_rows(dx.as<float>(), R.T, L.n_embd, xq.p, s);
    Tab* d = dtab.as<Tab>();
    for (int p = 0; p < (hf == 2 ? 3 : 2); ++p) {
        int cg = 0, ce = 0;
        hit_first_caps(p, R.T, 8, cg, ce);
        K::native_expert_grouped_mmvq(L, d[p].grp_ptr, d[p].grp_start, &d[p].n_groups, d[p].ent_dst, d[p].ent_tok, cg, ce,
                                      xq.p, (uint8_t*) scratch.p + (size_t) p * one, out.as<float>(), s);
    }
    CK(cudaStreamSynchronize(s)); CK(cudaGetLastError()); CK(cudaStreamDestroy(s));
    return out.get<float>((size_t) R.NE * L.n_embd);
}

// One grouped call on the current device. which: 0 = native_expert_grouped_mmvq (decode), 1 = native_expert_grouped
// (prompt), 2 = V100 native_expert_rows, 3 = V100 native_expert_grouped
GpuRun run_grouped(const ExpertSet& S, const Routing& R, const std::vector<float>& x, int which, int cap_groups) {
    const auto& L = S.L;
    const bool v100 = which >= 2;
    Dev blob(S.blob.size()); blob.put(S.blob);
    std::vector<unsigned long long> ptr;
    for (auto i : R.ptr_index) ptr.push_back((unsigned long long) blob.p + i * L.bytes);
    Dev dptr(ptr.size() * 8), dstart(R.start.size() * 4), ddst(R.dst.size() * 4), dtok(R.tok.size() * 4), dng(4);
    dptr.put(ptr); dstart.put(R.start); ddst.put(R.dst); dtok.put(R.tok); dng.put(std::vector<int32_t>{R.groups});
    Dev dx(x.size() * 4); dx.put(x);
    const size_t xqb = (size_t) R.T * (L.n_embd / 32) * 36;
    Dev xq(xqb);
    const size_t scr = v100 ? V::native_expert_scratch_bytes(R.NE, L.n_ff) : K::native_expert_scratch_bytes(R.NE, L.n_ff);
    Dev scratch(scr); CK(cudaMemset(scratch.p, 0, scr));
    Dev out((size_t) R.NE * L.n_embd * 4); CK(cudaMemset(out.p, 0xff, out.n));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    if (v100) V::quantize_q8_1_rows(dx.as<float>(), R.T, L.n_embd, xq.p, s);
    else K::quantize_q8_1_rows(dx.as<float>(), R.T, L.n_embd, xq.p, s);
    const auto* P = dptr.as<unsigned long long>();
    if (which == 0) K::native_expert_grouped_mmvq(L, P, dstart.as<int32_t>(), dng.as<int32_t>(), ddst.as<int32_t>(), dtok.as<int32_t>(), R.NE, R.NE, xq.p, scratch.p, out.as<float>(), s);
    else if (which == 1) K::native_expert_grouped(L, P, dstart.as<int32_t>(), dng.as<int32_t>(), ddst.as<int32_t>(), dtok.as<int32_t>(), cap_groups, R.NE, xq.p, scratch.p, out.as<float>(), s);
    else if (which == 2) {
        if (!V::native_expert_rows(L, P, dstart.as<int32_t>(), dng.as<int32_t>(), ddst.as<int32_t>(), dtok.as<int32_t>(), R.groups, R.NE, R.max_group, xq.p, scratch.p, out.as<float>(), s))
            throw std::runtime_error("V100 native_expert_rows: format not handled");
    } else V::native_expert_grouped(L, P, dstart.as<int32_t>(), dng.as<int32_t>(), ddst.as<int32_t>(), dtok.as<int32_t>(), R.NE, R.NE, xq.p, scratch.p, out.as<float>(), s);
    CK(cudaStreamSynchronize(s)); CK(cudaGetLastError()); CK(cudaStreamDestroy(s));
    const size_t f = (size_t) R.NE * L.n_ff * 4, fa = (f + 255) & ~(size_t) 255;
    GpuRun g;
    g.out = out.get<float>((size_t) R.NE * L.n_embd);
    g.gate = scratch.get<float>((size_t) R.NE * L.n_ff, 0);
    g.up = scratch.get<float>((size_t) R.NE * L.n_ff, fa);
    g.hq = scratch.get<uint8_t>((size_t) R.NE * (L.n_ff / 32) * 36, 3 * fa);
    g.xq = xq.get<uint8_t>(xqb);
    finite_values(g.out); finite_values(g.gate); finite_values(g.up);
    return g;
}

struct Check { Err gu, down, chain; };
// Entry e of the grouped order checked against the CPU: gate/up from the GPU's x q8_1, down from the GPU's h q8_1,
// and the float chain.
Check check(const ExpertSet& S, const Routing& R, const std::vector<float>& x, const GpuRun& g, const std::vector<int>& entries) {
    const auto& L = S.L;
    const int H = (int) L.n_embd, F = (int) L.n_ff;
    std::vector<Check> part(entries.size());
    parallel_for((int) entries.size(), [&](int k) {
        const int e = entries[(size_t) k];
        const int i = R.dst[(size_t) e], t = R.tok[(size_t) e], ex = R.ent_expert[(size_t) e];
        const auto xs = std::vector<uint8_t>(g.xq.begin() + (size_t) t * (H / 32) * 36, g.xq.begin() + (size_t) (t + 1) * (H / 32) * 36);
        const auto xh = q8_1_values(xs, (size_t) H);
        const auto hs = std::vector<uint8_t>(g.hq.begin() + (size_t) e * (F / 32) * 36, g.hq.begin() + (size_t) (e + 1) * (F / 32) * 36);
        const auto hh = q8_1_values(hs, (size_t) F);
        const float* xf = x.data() + (size_t) t * H;
        std::vector<double> h((size_t) F);
        Check c;
        for (int r = 0; r < F; ++r) {
            const float* wg = S.wg[(size_t) ex].data() + (size_t) r * H;
            const float* wu = S.wu[(size_t) ex].data() + (size_t) r * H;
            c.gu.add(g.gate[(size_t) e * F + r], dot(wg, xh.data(), H));
            c.gu.add(g.up[(size_t) e * F + r], dot(wu, xh.data(), H));
            double gv = dot(wg, xf, H), uv = dot(wu, xf, H);
            gv = std::min<double>(gv, L.clamp); uv = std::min<double>(std::max<double>(uv, -L.clamp), L.clamp);
            h[(size_t) r] = gv / (1 + std::exp(-gv)) * uv;
        }
        for (int r = 0; r < H; ++r) {
            const float* wd = S.wd[(size_t) ex].data() + (size_t) r * F;
            const double gpu = g.out[(size_t) i * H + r];
            c.down.add(gpu, dot(wd, hh.data(), F));
            double s = 0; for (int j = 0; j < F; ++j) s += (double) wd[j] * h[(size_t) j];
            c.chain.add(gpu, s);
        }
        part[(size_t) k] = c;
    });
    Check all;
    for (auto& c : part) { all.gu.merge(c.gu); all.down.merge(c.down); all.chain.merge(c.chain); }
    return all;
}

struct Cmp { double max_abs = 0; uint64_t differ = 0, n = 0; };
Cmp compare_rows(const GpuRun& a, const GpuRun& b, const Routing& R, int H) {
    Cmp c;
    for (int i = 0; i < R.NE; ++i) for (int r = 0; r < H; ++r) {
        const float x = a.out[(size_t) i * H + r], y = b.out[(size_t) i * H + r];
        ++c.n; if (std::memcmp(&x, &y, 4)) ++c.differ;
        c.max_abs = std::max(c.max_abs, (double) std::fabs(x - y));
    }
    return c;
}

// entries to check on the CPU: all for decode; for a prompt chunk the largest groups' first entries (the MMA path)
// and the smallest groups' (the small-group MMVQ path), at most `limit`
std::vector<int> sample_entries(const Routing& R, int limit) {
    std::vector<int> all;
    if (R.NE <= limit) { all.resize((size_t) R.NE); std::iota(all.begin(), all.end(), 0); return all; }
    std::vector<int> g(R.groups); std::iota(g.begin(), g.end(), 0);
    std::sort(g.begin(), g.end(), [&](int a, int b) { return R.start[a + 1] - R.start[a] > R.start[b + 1] - R.start[b]; });
    for (int k = 0; (int) all.size() < limit && k < R.groups; ++k) {
        const int gg = k % 2 ? g[(size_t) (R.groups - 1 - k / 2)] : g[(size_t) (k / 2)];
        for (int e = R.start[gg]; e < R.start[gg + 1] && e < R.start[gg] + 3 && (int) all.size() < limit; ++e) all.push_back(e);
    }
    return all;
}

void experts(const Model& m, const std::vector<int>& layers, bool use_v100, bool prompt) {
    if (use_v100 && dev100 < 0) throw std::runtime_error("--v100 requested but V100 unavailable");
    Reader rd(m);
    const int H = (int) m.hparams.embedding_length, F = (int) m.hparams.expert_feed_forward_length;
    for (int il : layers) {
        const auto* g = m.expert_role(il, Role::gate); const auto* u = m.expert_role(il, Role::up); const auto* d = m.expert_role(il, Role::down);
        if (!g || !u || !d) throw std::runtime_error("layer has no experts");
        ExpertSet S;
        S.L = K::native_expert_layout(g->type, d->type, H, F);
        S.L.clamp = (float) m.hparams.swiglu_clamp_exp.at((size_t) il);
        if (g->slice_bytes != S.L.up_off || u->slice_bytes != S.L.up_off || d->slice_bytes != S.L.bytes - S.L.down_off)
            throw std::runtime_error("slice / layout mismatch");
        std::mt19937 rng(530u + (uint32_t) il);
        std::vector<int> all(288); std::iota(all.begin(), all.end(), 0); std::shuffle(all.begin(), all.end(), rng);
        S.ids.assign(all.begin(), all.begin() + 32);
        S.blob.resize(S.ids.size() * S.L.bytes);
        for (size_t k = 0; k < S.ids.size(); ++k) {
            rd.read(m.expert_slice(il, Role::gate, S.ids[k]), S.blob.data() + k * S.L.bytes);
            rd.read(m.expert_slice(il, Role::up, S.ids[k]), S.blob.data() + k * S.L.bytes + S.L.up_off);
            rd.read(m.expert_slice(il, Role::down, S.ids[k]), S.blob.data() + k * S.L.bytes + S.L.down_off);
        }
        S.wg.resize(S.ids.size()); S.wu.resize(S.ids.size()); S.wd.resize(S.ids.size());
        parallel_for((int) S.ids.size(), [&](int k) {
            const uint8_t* b = S.blob.data() + (size_t) k * S.L.bytes;
            S.wg[(size_t) k] = dequant(g->type, b, (int64_t) F * H);
            S.wu[(size_t) k] = dequant(u->type, b + S.L.up_off, (int64_t) F * H);
            S.wd[(size_t) k] = dequant(d->type, b + S.L.down_off, (int64_t) H * F);
        });
        auto report = [&](const char* path, int T, const Routing& R, const Check& c, const std::string& extra) {
            std::printf("RESULT {\"test\":\"experts\",\"layer\":%d,\"gu_type\":%d,\"d_type\":%d,\"path\":\"%s\",\"T\":%d,\"entries\":%d,"
                        "\"groups\":%d,\"max_group\":%d,\"checked\":%llu,%s,%s,%s%s}\n", il, S.L.gu_type, S.L.d_type, path, T, R.NE, R.groups,
                        R.max_group, (unsigned long long) (c.chain.n / (uint64_t) H), c.gu.json("gate_up").c_str(), c.down.json("down").c_str(),
                        c.chain.json("chain").c_str(), extra.c_str());
            const double gu_limit = S.L.gu_type == 16 || S.L.gu_type == 22 ? 1e-4 : 2e-6;
            const double down_limit = S.L.d_type == 18 ? 5e-5 : 2e-6;
            accept(c.gu, gu_limit, gu_limit, "expert gate/up");
            accept(c.down, down_limit, down_limit, "expert down");
            accept(c.chain, .05, .02, "expert chain");
        };
        for (int T : {1, 2, 3, 4}) {
            const Routing R = route(T, (int) S.ids.size(), 1000u + (uint32_t) (il * 10 + T));
            const auto x = random_x((size_t) T * H, 77u + (uint32_t) (il * 10 + T), 1.0f);
            CK(cudaSetDevice(dev5090));
            const GpuRun a = run_grouped(S, R, x, 0, R.NE);
            const auto ent = sample_entries(R, 1 << 20);
            report("5090-decode-mmvq", T, R, check(S, R, x, a, ent), "");
            for (int hf = 1; hf <= 2; ++hf) {             // GLM53FLASH-125: hit_first's phases, bitwise the one call
                const auto o = run_hit_first(S, R, x, hf, 4242u + (uint32_t) (il * 10 + T) * 3u + (uint32_t) hf);
                exact(std::memcmp(o.data(), a.out.data(), o.size() * sizeof(float)) != 0 ? 1u : 0u,
                      hf == 1 ? "hit_first 1 (H, M) / one call" : "hit_first 2 (H, A, B) / one call");
            }
            if (use_v100 && dev100 >= 0) {
                CK(cudaSetDevice(dev100));
                const GpuRun b = run_grouped(S, R, x, 2, R.NE);
                const GpuRun c = run_grouped(S, R, x, 3, R.NE);
                const Cmp bc = compare_rows(b, c, R, H), ba = compare_rows(b, a, R, H);
                char ex[256];
                std::snprintf(ex, sizeof ex, ",\"rows_vs_grouped\":{\"differ\":%llu,\"max_abs\":%.6g},\"v100_vs_5090\":{\"differ\":%llu,\"n\":%llu,\"max_abs\":%.6g}",
                              (unsigned long long) bc.differ, bc.max_abs, (unsigned long long) ba.differ, (unsigned long long) ba.n, ba.max_abs);
                report("v100-rows", T, R, check(S, R, x, b, ent), ex);
                report("v100-grouped", T, R, check(S, R, x, c, ent), "");
                exact(bc.differ, "V100 rows/grouped"); exact(ba.differ, "V100/5090");
                CK(cudaSetDevice(dev5090));
            }
        }
        if (!prompt) continue;
        CK(cudaSetDevice(dev5090));
        for (int T : {9, 64, 256}) {
            const Routing R = route(T, (int) S.ids.size(), 2000u + (uint32_t) (il * 10 + T));
            const auto x = random_x((size_t) T * H, 99u + (uint32_t) (il * 10 + T), 1.0f);
            const GpuRun a = run_grouped(S, R, x, 1, 288);          // the prompt path (MMA for groups >= 16)
            const GpuRun b = run_grouped(S, R, x, 0, R.NE);         // the MMVQ path on the same tables
            const auto ent = sample_entries(R, 48);
            int big = 0; for (int gg = 0; gg < R.groups; ++gg) big += R.start[gg + 1] - R.start[gg] >= 16;
            const Cmp ab = compare_rows(a, b, R, H);
            Err out_ab; for (size_t k = 0; k < a.out.size(); ++k) out_ab.add(a.out[k], b.out[k]);
            Err gu_ab; for (size_t k = 0; k < a.gate.size(); ++k) { gu_ab.add(a.gate[k], b.gate[k]); gu_ab.add(a.up[k], b.up[k]); }
            char ex[400];
            std::snprintf(ex, sizeof ex, ",\"groups_ge16\":%d,\"prompt_vs_mmvq_out\":{\"differ\":%llu,\"n\":%llu,\"max_abs\":%.6g},%s", big,
                          (unsigned long long) ab.differ, (unsigned long long) ab.n, ab.max_abs, gu_ab.json("prompt_vs_mmvq_gate_up").c_str());
            report("5090-prompt", T, R, check(S, R, x, a, ent), std::string(ex) + "," + out_ab.json("prompt_vs_mmvq_output"));
            accept(gu_ab, 2e-6, 2e-6, "prompt/MMVQ gate/up");
            accept(out_ab, .005, .003, "prompt/MMVQ output");
            if (!big) exact(ab.differ, "small-group prompt/MMVQ");
        }
    }
}

// ------------------------------------------------------------------------------------------------ dense matrices
void dense(const Model& m, const std::vector<std::string>& names) {
    Reader rd(m);
    CK(cudaSetDevice(dev5090));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    strata::glm::PrefillDenseMmq mmq;
    for (const auto& name : names) {
        const auto* t = m.tensor(name);
        if (!t) throw std::runtime_error("no tensor " + name);
        const int ni = (int) t->ne[0], no = (int) t->ne[1];
        const auto bytes = rd.read(Slice{t->shard, t->offset, t->bytes});
        const auto W = dequant(t->type, bytes.data(), (int64_t) ni * no);
        Dev w(bytes.size()); w.put(bytes);
        const bool big = no > 20000;
        for (int T : {1, 2, 3, 7, 8}) {
            if (big && T == 8) continue;
            const auto x = random_x((size_t) T * ni, 5u + (uint32_t) T, 1.0f);
            Dev dx(x.size() * 4); dx.put(x);
            Dev q(K::native_q8_1_bytes(ni, T)), y((size_t) T * no * 4);
            K::native_quantize_q8_1(dx.as<float>(), q.p, ni, T, s);
            K::native_mmvq(t->type, w.p, q.p, y.as<float>(), ni, no, T, s);
            CK(cudaStreamSynchronize(s));
            const auto gy = y.get<float>((size_t) T * no);
            const auto xh = q8_1_values(q.get<uint8_t>(q.n), (size_t) T * ni);
            const int chunks = 64;
            std::vector<Err> part((size_t) chunks), partc((size_t) chunks);
            parallel_for(chunks, [&](int c) {
                for (int r = c; r < no; r += chunks) for (int col = 0; col < T; ++col) {
                    const float* wr = W.data() + (size_t) r * ni;
                    part[(size_t) c].add(gy[(size_t) col * no + r], dot(wr, xh.data() + (size_t) col * ni, ni));
                    partc[(size_t) c].add(gy[(size_t) col * no + r], dot(wr, x.data() + (size_t) col * ni, ni));
                }
            });
            Err k, c; for (int i = 0; i < chunks; ++i) { k.merge(part[(size_t) i]); c.merge(partc[(size_t) i]); }
            std::printf("RESULT {\"test\":\"dense\",\"tensor\":\"%s\",\"type\":%d,\"K\":%d,\"M\":%d,\"path\":\"mmvq\",\"T\":%d,%s,%s}\n",
                        name.c_str(), t->type, ni, no, T, k.json("kernel").c_str(), c.json("chain").c_str());
            finite_values(gy);
            accept(k, 2e-6, 2e-6, "dense MMVQ kernel"); accept(c, .02, .01, "dense MMVQ chain");
        }
        if (big || !(t->type == 13 || t->type == 14 || t->type == 8)) continue;
        for (int T : {9, 17, 64, 512}) {
            const auto x = random_x((size_t) T * ni, 50u + (uint32_t) T, 1.0f);
            Dev dx(x.size() * 4); dx.put(x);
            Dev y((size_t) T * no * 4), y2((size_t) T * no * 4), q(K::native_q8_1_bytes(ni, 8));
            mmq.run(t->type, w.p, dx.as<float>(), y.as<float>(), ni, no, T, s);      // the engine's prompt path
            for (int c0 = 0; c0 < T; c0 += 8) {                                       // the engine's MMVQ fallback
                const int nc = std::min(8, T - c0);
                K::native_quantize_q8_1(dx.as<float>() + (size_t) c0 * ni, q.p, ni, nc, s);
                K::native_mmvq(t->type, w.p, q.p, y2.as<float>() + (size_t) c0 * no, ni, no, nc, s);
            }
            CK(cudaStreamSynchronize(s));
            const auto gy = y.get<float>((size_t) T * no), gy2 = y2.get<float>((size_t) T * no);
            std::vector<int> cols; for (int c = 0; c < T; c += std::max(1, T / 16)) cols.push_back(c);
            std::vector<Err> part(64);
            parallel_for(64, [&](int c) {
                for (int r = c; r < no; r += 64) for (int col : cols)
                    part[(size_t) c].add(gy[(size_t) col * no + r], dot(W.data() + (size_t) r * ni, x.data() + (size_t) col * ni, ni));
            });
            Err ch; for (auto& p : part) ch.merge(p);
            Err vs; for (size_t i = 0; i < gy.size(); ++i) vs.add(gy[i], gy2[i]);
            std::printf("RESULT {\"test\":\"dense\",\"tensor\":\"%s\",\"type\":%d,\"K\":%d,\"M\":%d,\"path\":\"mmq\",\"T\":%d,\"cols_checked\":%zu,%s,%s}\n",
                        name.c_str(), t->type, ni, no, T, cols.size(), ch.json("chain").c_str(), vs.json("mmq_vs_mmvq").c_str());
            finite_values(gy); finite_values(gy2);
            accept(ch, t->type == 13 ? .06 : .02, t->type == 13 ? .025 : .01, "dense MMQ chain");
            accept(vs, t->type == 13 ? .04 : .003, t->type == 13 ? .025 : .002, "MMQ/MMVQ");
        }
    }
    CK(cudaStreamDestroy(s));
}

// ------------------------------------------------------------------------------------------------ embedding rows
void embed(const Model& m, int rows) {
    Reader rd(m);
    const auto* t = m.tensor("token_embd.weight");
    const int H = (int) t->ne[0];
    const size_t row = t->bytes / (size_t) t->ne[1];
    std::mt19937 rng(17);
    std::uniform_int_distribution<int> pick(0, (int) t->ne[1] - 1);
    uint64_t values = 0, differ = 0;
    std::vector<float> a((size_t) H);
    for (int k = 0; k < rows; ++k) {
        const int tok = k == 0 ? 0 : k == 1 ? (int) t->ne[1] - 1 : pick(rng);
        const auto bytes = rd.read(Slice{t->shard, t->offset + (uint64_t) tok * row, row});
        const auto ref = dequant(t->type, bytes.data(), H);
        for (int b = 0; b < H / 256; ++b) {
            if (t->type == 12) strata::dequantize_q4_K(bytes.data() + (size_t) b * 144, a.data() + b * 256);
            else if (t->type == 14) strata::dequantize_q6_K(bytes.data() + (size_t) b * 210, a.data() + b * 256);
            else throw std::runtime_error("token_embd type");
        }
        finite_values(a); finite_values(ref);
        for (int j = 0; j < H; ++j) { ++values; differ += std::memcmp(&a[(size_t) j], &ref[(size_t) j], 4) != 0; }
    }
    std::printf("RESULT {\"test\":\"embed\",\"type\":%d,\"rows\":%d,\"values\":%llu,\"differ_from_ggml\":%llu}\n", t->type, rows,
                (unsigned long long) values, (unsigned long long) differ);
    if (!values) throw std::runtime_error("empty embedding check");
    exact(differ, "embedding/ggml");
}

// ------------------------------------------------------------------------------------------------ Q8_0 -> BF16
void convert(const Model& m, const Model* bf16) {
    Reader rd(m);
    std::unique_ptr<Reader> rb(bf16 ? new Reader(*bf16) : nullptr);
    uint64_t tensors = 0, values = 0, vs_ggml = 0, vs_pack = 0, pack_checked = 0;
    double max_abs = 0, max_rel = 0, d2 = 0, r2 = 0;
    for (const auto& t : m.tensors()) {
        if (!strata::glm::q8_0_loads_as_bf16(t.name)) continue;
        if (t.type != 8) { std::printf("NOTE %s type %d (not Q8_0)\n", t.name.c_str(), t.type); continue; }
        const uint64_t n = (uint64_t) t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        const auto bytes = rd.read(Slice{t.shard, t.offset, t.bytes});
        std::vector<uint16_t> mine((size_t) n);
        strata::glm::q8_0_to_bf16(bytes.data(), n, mine.data());
        const auto f = dequant(8, bytes.data(), (int64_t) n);       // ggml's Q8_0 values (exact in f32)
        for (uint64_t i = 0; i < n; ++i) {
            vs_ggml += mine[(size_t) i] != bf16_reference(f[(size_t) i]);
            const float b = strata::bf16_to_fp32(mine[(size_t) i]);
            const double d = std::fabs((double) b - f[(size_t) i]);
            max_abs = std::max(max_abs, d);
            if (f[(size_t) i] != 0) max_rel = std::max(max_rel, d / std::fabs((double) f[(size_t) i]));
            d2 += d * d; r2 += (double) f[(size_t) i] * f[(size_t) i];
        }
        if (bf16) {
            const auto* o = bf16->tensor(t.name);
            if (!o || o->type != 30 || o->bytes != n * 2) throw std::runtime_error("BF16 pack has no BF16 " + t.name);
            const auto ob = rb->read(Slice{o->shard, o->offset, o->bytes});
            vs_pack += std::memcmp(ob.data(), mine.data(), ob.size()) != 0;
            ++pack_checked;
        }
        ++tensors; values += n;
    }
    std::printf("RESULT {\"test\":\"convert\",\"tensors\":%llu,\"values\":%llu,\"bf16_differ_from_ggml_rne\":%llu,\"max_abs\":%.6g,"
                "\"max_rel\":%.6g,\"rms_rel\":%.6g,\"pack_tensors_checked\":%llu,\"pack_tensors_differ\":%llu}\n",
                (unsigned long long) tensors, (unsigned long long) values, (unsigned long long) vs_ggml, max_abs, max_rel,
                r2 > 0 ? std::sqrt(d2 / r2) : 0.0, (unsigned long long) pack_checked, (unsigned long long) vs_pack);
    if (!values) throw std::runtime_error("empty Q8_0 conversion check");
    exact(vs_ggml, "Q8_0/independent BF16 RNE"); exact(vs_pack, "BF16 pack");
    if (!std::isfinite(max_abs) || !std::isfinite(max_rel) || !std::isfinite(d2) || !std::isfinite(r2) || max_rel > 1.0/256 || (r2 > 0 && std::sqrt(d2/r2) > .002))
        throw std::runtime_error("BF16 rounding error exceeded contract");
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(x);
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc == 2 && std::string(argv[1]) == "bf16-edges") { bf16_edges(); return 0; }
        if (argc == 3 && std::string(argv[1]) == "gate-fixture") {
            const std::string kind = argv[2]; Err e;
            if (kind == "bits") exact(1, "injected mismatch");
            else if (kind == "nonfinite") { e.add(NAN, 1); accept(e, .01, .01, "injected NaN"); }
            else if (kind == "reference-nonfinite") { e.add(1, INFINITY); accept(e, .01, .01, "injected Inf reference"); }
            else if (kind == "threshold") { e.add(2, 1); accept(e, .01, .01, "injected excess"); }
            else throw std::invalid_argument("unknown gate fixture");
            return 0;
        }
        if (argc < 3) throw std::invalid_argument("usage: experts|dense|embed|convert <pack> ...");
        const std::string mode = argv[1];
        Model m; std::string err;
        if (!m.open(argv[2], err)) throw std::runtime_error(err);
        if (mode != "embed" && mode != "convert") find_devices();
        if (mode == "experts") {
            std::vector<int> layers; for (auto& s : split(argc > 3 ? argv[3] : "3")) layers.push_back(std::stoi(s));
            bool v100 = false, prompt = true;
            for (int i = 4; i < argc; ++i) { std::string a = argv[i]; if (a == "--v100") v100 = true; else if (a == "--no-prompt") prompt = false; else throw std::invalid_argument(a); }
            experts(m, layers, v100, prompt);
        } else if (mode == "dense") dense(m, split(argc > 3 ? argv[3] : ""));
        else if (mode == "embed") embed(m, argc > 3 ? std::stoi(argv[3]) : 512);
        else if (mode == "convert") {
            std::unique_ptr<Model> other;
            if (argc > 3) { other.reset(new Model); if (!other->open(argv[3], err)) throw std::runtime_error(err); }
            convert(m, other.get());
        } else throw std::invalid_argument("mode " + mode);
        std::printf("DONE %s\n", mode.c_str());
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 2; }
}
