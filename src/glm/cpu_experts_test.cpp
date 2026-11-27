// CPU only. Reads Model::expert_slice, never maps/loads the entire model.
#include "strata/glm/cpu_experts.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace strata::glm;
namespace {
using Clock = std::chrono::steady_clock;
struct DumpRecord { std::string dtype, file; size_t elements = 1; };
struct Dump {
    std::filesystem::path dir;
    std::map<std::pair<int, std::string>, DumpRecord> records;
    explicit Dump(const std::filesystem::path& path) : dir(path) {
        std::ifstream f(dir / "index.tsv");
        if (!f) throw std::runtime_error("cannot open oracle index.tsv");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line); std::array<std::string, 8> c;
            for (auto& field : c) if (!std::getline(ss, field, '\t')) throw std::runtime_error("bad oracle index row");
            if (!c[7].empty() && c[7].back() == '\r') c[7].pop_back();
            DumpRecord r{c[2], c[7], 1};
            for (int i = 3; i < 7; ++i) r.elements *= std::stoull(c[i]);
            if (!records.emplace(std::make_pair(std::stoi(c[0]), c[1]), r).second)
                throw std::runtime_error("duplicate oracle dump");
        }
    }
    template<class T> std::vector<T> get(int step, const std::string& name, size_t expected) const {
        const auto& r = records.at({step, name});
        const std::string dtype = sizeof(T) == 4 && std::is_same<T, float>::value ? "f32" : "i32";
        if (r.elements != expected || r.dtype != dtype) throw std::runtime_error("oracle shape/type mismatch: " + name);
        std::ifstream f(dir / r.file, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != static_cast<std::streamoff>(expected * sizeof(T)))
            throw std::runtime_error("oracle file size mismatch: " + name);
        f.seekg(0);
        std::vector<T> v(expected);
        if (!f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(expected * sizeof(T))))
            throw std::runtime_error("short oracle read: " + name);
        return v;
    }
};
struct Slices {
    const Model& model;
    std::vector<std::ifstream> files;
    explicit Slices(const Model& m) : model(m) {
        for (const auto& p : m.shard_paths()) {
            files.emplace_back(p, std::ios::binary);
            if (!files.back()) throw std::runtime_error("cannot open model shard");
        }
    }
    std::vector<uint8_t> blob(int il, int e, const CpuExpertFormat& fmt) {
        std::vector<uint8_t> result(fmt.blob_bytes);
        size_t at = 0;
        for (Role role : {Role::gate, Role::up, Role::down}) {
            const auto slice = model.expert_slice(il, role, e);
            if (at + slice.bytes > result.size()) throw std::runtime_error("expert blob overflow");
            auto& f = files.at(slice.shard);
            f.clear(); f.seekg(static_cast<std::streamoff>(slice.offset));
            if (!f.read(reinterpret_cast<char*>(result.data() + at), static_cast<std::streamsize>(slice.bytes)))
                throw std::runtime_error("short expert slice read");
            at += static_cast<size_t>(slice.bytes);
        }
        if (at != result.size()) throw std::runtime_error("expert blob size mismatch");
        return result;
    }
};
struct Error {
    double relative = 0, absolute = 0;
    size_t bit_differences = 0, values = 0;
    int layer = -1, step = -1, coordinate = -1;
    void note(const float* got, const float* expected, size_t n, int il, int s) {
        double delta = 0, peak = 1e-30; int coord = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(expected[i])) throw std::runtime_error("nonfinite expert output");
            const double d = std::fabs(static_cast<double>(got[i]) - expected[i]);
            if (d > delta) { delta = d; coord = static_cast<int>(i); }
            peak = (std::max)(peak, std::fabs(static_cast<double>(expected[i])));
            bit_differences += std::memcmp(got + i, expected + i, sizeof(float)) != 0;
        }
        values += n;
        if (layer == -1 || delta / peak > relative) { relative = delta / peak; layer = il; step = s; coordinate = coord; absolute = delta; }
    }
    void report(const char* label) const {
        std::printf("%-24s max_rel=%.9e abs_at_worst=%.9e il=%d s=%d coord=%d bit_diff=%zu/%zu %s\n",
                    label, relative, absolute, layer, step, coordinate, bit_differences, values,
                    relative <= 1e-5 ? "PASS" : "FAIL");
    }
};
std::vector<float> combine(const std::vector<float>& out, const float* weights, int token) {
    std::vector<float> y(4096);
    for (int r = 0; r < 4096; ++r) {
        float v = weights[0] * out[(token * 8) * 4096 + r];
        for (int slot = 1; slot < 8; ++slot) v += weights[slot] * out[(token * 8 + slot) * 4096 + r];
        y[r] = v;
    }
    return y;
}
// Direct row-dot comparison isolates floating-point accumulation from down-input quantization.
void row_parity(const CpuExpertFormat& f, const uint8_t* blob, const float* x, Error& err, Error& compatible, int il) {
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_K, 4096));
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, q.data(), 4096);
    std::vector<float> fast(2048), ref(2048);
    const void* acts[] = {q.data()}; float* outputs[] = {fast.data()};
    strata::kernels::cpu::iq512_rows(f.gate_up_type, blob, f.gate_up_row, 4096, acts, 1, outputs, 0, 2048);
    const auto dot = ggml_get_type_traits_cpu(static_cast<ggml_type>(f.gate_up_type))->vec_dot;
    for (int r = 0; r < 2048; ++r) dot(4096, &ref[r], 0, blob + r * f.gate_up_row, 0, q.data(), 0, 1);
    err.note(fast.data(), ref.data(), 2048, il, 1);
    strata::kernels::cpu::iq512_rows_ggml(f.gate_up_type, blob, f.gate_up_row, 4096, acts, 1, outputs, 0, 2048);
    compatible.note(fast.data(), ref.data(), 2048, il, 1);
}

bool test(Model& m, const Dump& dump, const std::vector<int>& layers) {
    Slices reader(m);
    CpuExperts exact(8, CpuExpertBackend::ggml), fast(8);
    Error oracle_exact, oracle_fast, oracle_single, raw_parity, compatible_rows, expert_parity, batch_parity;
    size_t checked = 0, read_bytes = 0;
    for (int il : layers) {
        const auto fmt = CpuExpertFormat::from_layer(m, il);
        std::map<int, std::vector<uint8_t>> blobs;
        std::array<CpuExpertEntry, 32> entries;
        std::vector<float> x, weights, expected;
        for (int s = 1; s <= 4; ++s) {
            auto input = dump.get<float>(s, "ffn_norm-" + std::to_string(il), 4096);
            auto ids = dump.get<int32_t>(s, "ffn_moe_topk-" + std::to_string(il), 8);
            auto w = dump.get<float>(s, "ffn_moe_weights_scaled-" + std::to_string(il), 8);
            auto y = dump.get<float>(s, "ffn_moe_out-" + std::to_string(il), 4096);
            x.insert(x.end(), input.begin(), input.end()); weights.insert(weights.end(), w.begin(), w.end());
            expected.insert(expected.end(), y.begin(), y.end());
            for (int slot = 0; slot < 8; ++slot) {
                if (!blobs.count(ids[slot])) { blobs.emplace(ids[slot], reader.blob(il, ids[slot], fmt)); read_bytes += fmt.blob_bytes; }
                const int e = (s - 1) * 8 + slot;
                entries[e] = {blobs.at(ids[slot]).data(), s - 1, e};
            }
        }
        std::vector<float> ref(32 * 4096), got(ref.size()), single(ref.size());
        exact.compute(fmt, entries.data(), 32, x.data(), 4, ref.data(), 32);
        fast.compute(fmt, entries.data(), 32, x.data(), 4, got.data(), 32);
        for (int t = 0; t < 4; ++t) {
            std::array<CpuExpertEntry, 8> one;
            for (int slot = 0; slot < 8; ++slot) one[slot] = {entries[t * 8 + slot].blob, 0, slot};
            fast.compute(fmt, one.data(), 8, x.data() + t * 4096, 1, single.data() + t * 8 * 4096, 8);
            const auto a = combine(ref, weights.data() + t * 8, t);
            const auto b = combine(got, weights.data() + t * 8, t);
            const auto c = combine(single, weights.data() + t * 8, t);
            oracle_exact.note(a.data(), expected.data() + t * 4096, 4096, il, t + 1);
            oracle_fast.note(b.data(), expected.data() + t * 4096, 4096, il, t + 1);
            oracle_single.note(c.data(), expected.data() + t * 4096, 4096, il, t + 1);
            expert_parity.note(got.data() + t * 8 * 4096, ref.data() + t * 8 * 4096, 8 * 4096, il, t + 1);
            batch_parity.note(got.data() + t * 8 * 4096, single.data() + t * 8 * 4096, 8 * 4096, il, t + 1);
            ++checked;
        }
        if (fast.uses_avx512()) row_parity(fmt, entries[0].blob, x.data(), raw_parity, compatible_rows, il);
        std::printf("layer %2d %-5s+%-6s experts=%zu cumulative_worst exact=%.3e fast=%.3e single=%.3e\n",
                    il, type_name(fmt.gate_up_type), type_name(fmt.down_type), blobs.size(), oracle_exact.relative,
                    oracle_fast.relative, oracle_single.relative);
        // Verify wake from park and output-slot mapping, including a 4-token shared expert.
        if (il == layers.front()) {
            std::array<CpuExpertEntry, 4> shared;
            for (int t = 0; t < 4; ++t) shared[t] = {entries[0].blob, t, 3 - t};
            std::vector<float> baseline(4 * 4096), actual(4 * 4096);
            exact.compute(fmt, shared.data(), 4, x.data(), 4, baseline.data(), 4);
            for (int n : {1, 4, 8, 16}) {
                CpuExperts pool(n);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                pool.compute(fmt, shared.data(), 4, x.data(), 4, actual.data(), 4);
                // Vary 0..4 entries, T=1..4 and spin/park over many consecutive generations.
                for (int iteration = 0; iteration < 80; ++iteration) {
                    const int count = iteration % 5;
                    if (iteration % 10 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (count == 0) { pool.compute(fmt, nullptr, 0, nullptr, 1, nullptr, 0); continue; }
                    exact.compute(fmt, shared.data(), count, x.data(), count, baseline.data(), 4);
                    pool.compute(fmt, shared.data(), count, x.data(), count, actual.data(), 4);
                    for (int j = 0; j < count; ++j)
                        expert_parity.note(actual.data() + shared[j].output_slot * 4096,
                                           baseline.data() + shared[j].output_slot * 4096, 4096, il, 0);
                }
                expert_parity.note(actual.data(), baseline.data(), actual.size(), il, 0);
                pool.compute(fmt, nullptr, 0, nullptr, 1, nullptr, 0);
                auto invalid = shared; invalid[1].output_slot = invalid[0].output_slot;
                bool rejected = false;
                try { pool.compute(fmt, invalid.data(), 4, x.data(), 4, actual.data(), 4); }
                catch (const std::invalid_argument&) { rejected = true; }
                if (!rejected) throw std::runtime_error("duplicate slot accepted");
                pool.compute(fmt, shared.data(), 4, x.data(), 4, actual.data(), 4);
            }
        }
    }
    // NextN is absent from oracle run1; test its Q2_K/Q3_K execution against ggml,
    // using real slices and all four oracle input tokens (this is not NextN oracle parity).
    {
        const auto f = CpuExpertFormat::from_layer(m, 45);
        const auto b = reader.blob(45, 0, f);
        std::vector<float> x, a(4 * 4096), z(a.size());
        std::array<CpuExpertEntry, 4> e;
        for (int t = 0; t < 4; ++t) {
            auto input = dump.get<float>(t + 1, "ffn_norm-3", 4096);
            x.insert(x.end(), input.begin(), input.end()); e[t] = {b.data(), t, t};
        }
        exact.compute(f, e.data(), 4, x.data(), 4, a.data(), 4);
        fast.compute(f, e.data(), 4, x.data(), 4, z.data(), 4);
        Error nextn; nextn.note(z.data(), a.data(), a.size(), 45, 0); nextn.report("NextN vs ggml");
        if (nextn.bit_differences) throw std::runtime_error("NextN ggml execution mismatch");
    }
    oracle_exact.report("oracle ggml T4"); oracle_fast.report("oracle fast T4"); oracle_single.report("oracle fast T1");
    raw_parity.report("legacy IQ512 vs ggml"); compatible_rows.report("ordered IQ512 vs ggml");
    expert_parity.report("unweighted fast vs ggml"); batch_parity.report("fast T4 vs T1");
    std::printf("checked=%zu (full target=168) sliced_weight_bytes=%zu backend=%s\n", checked, read_bytes,
                fast.uses_avx512() ? "AVX512 IQ + ggml others" : "ggml");
    return oracle_exact.relative <= 1e-5 && oracle_fast.relative <= 1e-5 && oracle_single.relative <= 1e-5 &&
           compatible_rows.bit_differences == 0 && expert_parity.relative <= 1e-5 && batch_parity.relative <= 1e-5;
}

void bench(Model& m, const Dump& dump, int experts, int passes) {
    if (experts < 32 || experts > 288 || experts % 32 != 0) throw std::invalid_argument("bench experts must be a multiple of 32 in 32..288");
    if (passes < 1) throw std::invalid_argument("bench passes must be positive");
    Slices reader(m);
    std::vector<float> x;
    for (int s = 1; s <= 4; ++s) {
        const auto input = dump.get<float>(s, "ffn_norm-3", 4096); x.insert(x.end(), input.begin(), input.end());
    }
    std::printf("BENCH units=decimal_GB/s threads=workers passes=%d experts=%d ceiling=42GB/s\n", passes, experts);
    std::printf("BENCH_CSV layer,gu,down,backend,threads,case,working_set_GB,ms,unique_GBs,logical_GBs,input_ms,gu_ms,quant_ms,down_ms\n");
    for (int il : {3, 11, 12}) {
        const auto fmt = CpuExpertFormat::from_layer(m, il);
        std::vector<std::vector<uint8_t>> blobs;
        for (int e = 0; e < experts; ++e) blobs.push_back(reader.blob(il, e, fmt));
        const double bytes = static_cast<double>(experts) * fmt.blob_bytes;
        std::printf("loaded layer=%d bytes=%.0f (RAM once, disk outside timing)\n", il, bytes);
        for (CpuExpertBackend backend : {CpuExpertBackend::ggml, CpuExpertBackend::automatic}) {
            for (int n : {1, 4, 8, 16}) {
                CpuExperts pool(n, backend);
                for (int mode = 0; mode < 3; ++mode) {
                    const int tokens = mode == 0 ? 1 : 4;
                    const int per_call = mode == 2 ? 32 : 8;
                    const char* label = mode == 0 ? "T1" : mode == 1 ? "T4_shared" : "T4_distinct";
                    std::array<CpuExpertEntry, 32> entries;
                    std::vector<float> out(32 * 4096);
                    CpuExpertTiming total{};
                    // Warm workers/code paths, then sweep >L3; each pass processes each distinct blob once.
                    entries[0] = {blobs[0].data(), 0, 0};
                    pool.compute(fmt, entries.data(), 1, x.data(), tokens, out.data(), 32);
                    const auto start = Clock::now();
                    double checksum = 0;
                    for (int pass = 0; pass < passes; ++pass) {
                        for (int e0 = 0; e0 < experts; e0 += per_call) {
                            int count = 0;
                            for (int e = e0; e < e0 + per_call; ++e) {
                                const int nt = mode == 1 ? 4 : 1;
                                for (int t = 0; t < nt; ++t) {
                                    entries[count] = {blobs[e].data(), mode == 2 ? (e % 4) : t, count}; ++count;
                                }
                            }
                            CpuExpertTiming timing;
                            pool.compute(fmt, entries.data(), count, x.data(), tokens, out.data(), 32, &timing);
                            total.input_ms += timing.input_ms; total.gate_up_ms += timing.gate_up_ms;
                            total.quant_ms += timing.quant_ms; total.down_ms += timing.down_ms;
                            checksum += out[(e0 + pass) % (count * 4096)];
                        }
                    }
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / passes;
                    const double gbps = bytes / (ms * 1e6);
                    std::printf("BENCH_CSV %d,%s,%s,%s,%d,%s,%.6f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                                il, type_name(fmt.gate_up_type), type_name(fmt.down_type), pool.uses_avx512() ? "avx512" : "ggml",
                                n, label, bytes / 1e9, ms, gbps, gbps * (mode == 1 ? 4 : 1), total.input_ms / passes,
                                total.gate_up_ms / passes, total.quant_ms / passes, total.down_ms / passes);
                    if (!std::isfinite(checksum)) throw std::runtime_error("nonfinite benchmark checksum");
                }
            }
        }
    }
}
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string pack = "packs/glm53-ud-iq3xxs", dumps = "/path/to/dumps/run1";
        bool run_test = true, run_bench = false;
        int experts = 224, passes = 3;
        std::vector<int> layers;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() -> std::string { if (++i == argc) throw std::invalid_argument("missing option value"); return argv[i]; };
            if (arg == "--pack") pack = value();
            else if (arg == "--dumps") dumps = value();
            else if (arg == "--bench") { run_test = false; run_bench = true; }
            else if (arg == "--all") { run_test = true; run_bench = true; }
            else if (arg == "--experts") experts = std::stoi(value());
            else if (arg == "--passes") passes = std::stoi(value());
            else if (arg == "--layers") { std::istringstream ss(value()); std::string l; while (std::getline(ss, l, ',')) layers.push_back(std::stoi(l)); }
            else throw std::invalid_argument("usage: strata-glm-cpu-experts-test [--pack DIR] [--dumps DIR] [--bench|--all] [--experts 224] [--passes 3] [--layers 3,11,12]");
        }
        if (layers.empty()) for (int il = 3; il <= 44; ++il) layers.push_back(il);
        Model model; std::string err;
        if (!model.open(pack, err)) throw std::runtime_error(err);
        const auto nextn = CpuExpertFormat::from_layer(model, 45);
        std::printf("CPU only; NextN format=%s+%s bytes=%zu\n", type_name(nextn.gate_up_type), type_name(nextn.down_type), nextn.blob_bytes);
        Dump dump(dumps);
        bool ok = true;
        if (run_test) ok = test(model, dump, layers);
        if (run_bench) bench(model, dump, experts, passes);
        return ok ? 0 : 1;
    } catch (const std::exception& e) { std::fprintf(stderr, "ERROR: %s\n", e.what()); return 2; }
}
