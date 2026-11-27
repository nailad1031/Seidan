#include "strata/glm/v100_tier.hpp"
#include "strata/glm/cpu_experts.hpp"
#include "v100_iq_kernels.hpp"                          // W234 Part 2: native_expert_layout (synthetic formats)
#include "ggml.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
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
#include <type_traits>
#include <vector>
using namespace strata::glm;
namespace {
using Clock = std::chrono::steady_clock;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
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
        fill(il, e, result.data(), result.size());
        return result;
    }
    void fill(int il, int e, uint8_t* destination, size_t bytes) {
        size_t at = 0;
        for (Role role : {Role::gate, Role::up, Role::down}) {
            const auto slice = model.expert_slice(il, role, e);
            if (at + slice.bytes > bytes) throw std::runtime_error("expert blob overflow");
            auto& f = files.at(slice.shard);
            f.clear(); f.seekg(static_cast<std::streamoff>(slice.offset));
            if (!f.read(reinterpret_cast<char*>(destination + at), static_cast<std::streamsize>(slice.bytes)))
                throw std::runtime_error("short expert slice read");
            at += static_cast<size_t>(slice.bytes);
        }
        if (at != bytes) throw std::runtime_error("expert blob size mismatch");
    }
};
double rel(const float* a, const float* b, size_t n) {
    double delta = 0, peak = 1e-30;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite result");
        delta = std::max(delta, std::fabs(double(a[i]) - b[i])); peak = std::max(peak, std::fabs(double(b[i])));
    }
    return delta / peak;
}
std::vector<float> combine(const float* parts, const float* weights, int tokens, int k = 8) {
    std::vector<float> result(tokens * 4096);
    for (int t = 0; t < tokens; ++t) for (int r = 0; r < 4096; ++r) {
        float sum = weights[t * 8] * parts[t * k * 4096 + r];
        for (int j = 1; j < k; ++j) sum = std::fma(weights[t * 8 + j], parts[(t * k + j) * 4096 + r], sum);
        result[t * 4096 + r] = sum;
    }
    return result;
}
// Independent ggml scalar weight expansion and CPU Q8_1 rounding (F16 d).
// Double dot accumulation is a formula check, not CUDA's lane/integer reduction order.
std::vector<float> matvec(int type, const uint8_t* w, size_t row_bytes, const float* x, int ni, int no) {
    const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(type));
    if (!traits->to_float) throw std::runtime_error("missing dequantizer");
    std::vector<float> xq(ni), row(ni), y(no);
    for (int b = 0; b < ni; b += 32) {
        float amax = 0;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d = amax / 127.f, dh = __half2float(__float2half_rn(d));
        for (int j = 0; j < 32; ++j) xq[b + j] = amax == 0 ? 0 : std::round(x[b + j] / d) * dh;
    }
    for (int r = 0; r < no; ++r) {
        traits->to_float(w + r * row_bytes, row.data(), ni);
        double sum = 0;
        for (int j = 0; j < ni; ++j) sum += double(row[j]) * xq[j];
        y[r] = float(sum);
    }
    return y;
}
std::vector<float> formula(const CpuExpertFormat& f, const uint8_t* blob, const float* x) {
    auto gate = matvec(f.gate_up_type, blob, f.gate_up_row, x, 4096, 2048);
    auto up = matvec(f.gate_up_type, blob + f.up_offset, f.gate_up_row, x, 4096, 2048);
    for (int i = 0; i < 2048; ++i) {
        const float g = std::min(gate[i], f.clamp), u = std::clamp(up[i], -f.clamp, f.clamp);
        gate[i] = (g / (1.f + std::exp(-g))) * u;
    }
    return matvec(f.down_type, blob + f.down_offset, f.down_row, gate.data(), 2048, 4096);
}
struct Pinned {
    float* x = nullptr;
    Pinned() { ck(cudaHostAlloc(reinterpret_cast<void**>(&x), 4 * 4096 * sizeof(float), cudaHostAllocPortable)); }
    ~Pinned() { if (x) cudaFreeHost(x); }
};
void invalid_calls(V100Tier& tier, int il, const float* x, const std::array<V100Entry,32>& entries) {
    auto rejects = [](auto fn) { bool rejected = false; try { fn(); } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("invalid tier call accepted"); };
    rejects([&] { tier.begin(il, x, 5, entries.data(), 1); });
    rejects([&] { tier.begin(il, x, 4, entries.data(), 33); });
    auto duplicate = entries; duplicate[1].output_slot = duplicate[0].output_slot;
    rejects([&] { tier.begin(il, x, 4, duplicate.data(), 2); });
    auto bad = entries; bad[0].expert = 288;
    rejects([&] { tier.begin(il, x, 4, bad.data(), 1); });
    tier.begin(il, nullptr, 1, nullptr, 0); tier.finish();
    if (tier.result_rows() != 0) throw std::runtime_error("empty rows");
    tier.begin(il, nullptr, 4, nullptr, 0, V100Wait::mapped_flag, V100Return::weighted_sum); tier.finish();
    for (int i = 0; i < 4 * 4096; ++i) if (tier.results()[i] != 0) throw std::runtime_error("empty sum");
}
void bench(V100Tier& tier, int il, Pinned& input, const std::array<V100Entry,32>& selected, int passes) {
    for (int tokens : {1,4}) for (int k = 1; k <= 8; ++k) {
        std::array<V100Entry,32> e{}; int n = 0;
        for (int t = 0; t < tokens; ++t) for (int j = 0; j < k; ++j) e[n++] = selected[t * 8 + j];
        for (auto mode : {V100Return::expert_rows, V100Return::weighted_sum})
        for (auto wait : {V100Wait::event, V100Wait::mapped_flag}) {
            std::vector<double> elapsed; elapsed.reserve(passes); V100Timing avg{};
            for (int p = -8; p < passes; ++p) {
                const auto start = Clock::now(); tier.begin(il, input.x, tokens, e.data(), n, wait, mode); tier.finish();
                const double us = std::chrono::duration<double,std::micro>(Clock::now() - start).count();
                const auto timing = tier.timing();
                if (p >= 0) { elapsed.push_back(us); avg.input_ms += timing.input_ms; avg.compute_ms += timing.compute_ms;
                    avg.combine_ms += timing.combine_ms; avg.output_ms += timing.output_ms; }
            }
            std::sort(elapsed.begin(), elapsed.end());
            const double median = elapsed[elapsed.size()/2];
            const double xfer_us = (avg.input_ms + avg.output_ms) * 1000 / passes;
            std::printf("BENCH_CSV %d,%d,%d,%s,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.3f\n", il,tokens,k,
                mode == V100Return::expert_rows ? "rows" : "sum", wait == V100Wait::event ? "event" : "flag",
                median,elapsed[std::min(elapsed.size()-1,size_t(elapsed.size()*.99))],avg.input_ms*1000/passes,
                avg.compute_ms*1000/passes,avg.combine_ms*1000/passes,avg.output_ms*1000/passes,xfer_us/median,
                tokens*4096*4 + (mode == V100Return::expert_rows ? n : tokens)*4096*4,n*1e6/median);
        }
    }
}
void transfer_probe(int passes) {
    float *host=nullptr,*device=nullptr;
    cudaStream_t stream=nullptr; std::array<cudaEvent_t,3> events{};
    ck(cudaHostAlloc(reinterpret_cast<void**>(&host),32*4096*sizeof(float),cudaHostAllocPortable));
    ck(cudaMalloc(reinterpret_cast<void**>(&device),32*4096*sizeof(float)));
    ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(auto& e:events) ck(cudaEventCreate(&e));
    ck(cudaMemsetAsync(device,0,32*4096*sizeof(float),stream)); ck(cudaStreamSynchronize(stream));
    std::memset(host,0,32*4096*sizeof(float));
    std::printf("TRANSFER_CSV T,k,return,median_us,input_us,output_us,input_bytes,output_bytes\n");
    for(int t:{1,4}) for(int k=1;k<=8;++k) for(int summed:{0,1}) {
        const size_t input_bytes=t*4096*sizeof(float),output_bytes=t*(summed?1:k)*4096*sizeof(float);
        std::vector<double> times; float input_ms=0,output_ms=0;
        for(int p=-8;p<passes;++p) {
            const auto start=Clock::now();
            ck(cudaEventRecord(events[0],stream));
            ck(cudaMemcpyAsync(device,host,input_bytes,cudaMemcpyHostToDevice,stream));
            ck(cudaEventRecord(events[1],stream));
            ck(cudaMemcpyAsync(host,device,output_bytes,cudaMemcpyDeviceToHost,stream));
            ck(cudaEventRecord(events[2],stream)); ck(cudaEventSynchronize(events[2]));
            const double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if(p>=0) { float a,b; ck(cudaEventElapsedTime(&a,events[0],events[1])); ck(cudaEventElapsedTime(&b,events[1],events[2]));
                input_ms+=a;output_ms+=b;times.push_back(us); }
        }
        std::sort(times.begin(),times.end());
        std::printf("TRANSFER_CSV %d,%d,%s,%.3f,%.3f,%.3f,%zu,%zu\n",t,k,summed?"sum":"rows",times[times.size()/2],
            input_ms*1000/passes,output_ms*1000/passes,input_bytes,output_bytes);
    }
    for(auto e:events) cudaEventDestroy(e);
    cudaStreamDestroy(stream);cudaFree(device);cudaFreeHost(host);
}
void capacity(Model& model,int count) {
    if(count<1 || count>42*288) throw std::invalid_argument("host count bounds");
    std::vector<V100Tier::Format> formats(model.layers.size());
    for(int il=3;il<=44;++il) formats[il]=V100Tier::format(model,il);
    V100Tier::Selection selected;
    for(int e=0;e<288 && int(selected.size())<count;++e)
        for(int il=3;il<=44 && int(selected.size())<count;++il) selected.emplace_back(il,e);
    Slices reader(model); V100Tier tier;
    tier.open(0,selected,[&](int il,int e,uint8_t* dst,size_t bytes){reader.fill(il,e,dst,bytes);},formats);
    tier.set_timing(true);
    // Exercise simultaneous resident formats at capacity, including shared experts.
    Pinned input; for(int i=0;i<4*4096;++i) input.x[i]=std::sin(float(i)*.01f);
    for(int il:{3,11,12}) if(tier.slot_of(il,0)>=0) {
        std::array<V100Entry,4> e{};for(int t=0;t<4;++t)e[t]={0,t,t*8,1.f};
        tier.begin(il,input.x,4,e.data(),4);tier.finish();
        for(int i=0;i<4*4096;++i) if(!std::isfinite(tier.results()[i]))throw std::runtime_error("capacity compute");
    }
    std::printf("CAPACITY experts=%d bytes=%llu load_s=%.6f PASS\n",count,
        static_cast<unsigned long long>(tier.hosted_bytes()),tier.load_seconds());
}
bool run(Model& model, const Dump& dump, const std::vector<int>& layers, bool benchmark, int passes) {
    std::vector<V100Tier::Format> formats(model.layers.size());
    for (int il = 3; il <= 44; ++il) formats[il] = V100Tier::format(model, il);
    Slices reader(model); CpuExperts cpu(8, CpuExpertBackend::ggml); Pinned input;
    double worst_oracle = 0, worst_cpu = 0, worst_formula = 0, worst_sum = 0, worst_t1 = 0, worst_regroup = 0;
    int checked = 0;
    for (int il : layers) {
        const auto f = CpuExpertFormat::from_layer(model, il);
        std::map<int,std::vector<uint8_t>> blobs;
        std::array<V100Entry,32> entries{}; std::array<CpuExpertEntry,32> cpu_entries{};
        std::vector<float> weights, expected;
        for (int t = 0; t < 4; ++t) {
            const auto x = dump.get<float>(t+1,"ffn_norm-"+std::to_string(il),4096);
            const auto ids = dump.get<int32_t>(t+1,"ffn_moe_topk-"+std::to_string(il),8);
            const auto w = dump.get<float>(t+1,"ffn_moe_weights_scaled-"+std::to_string(il),8);
            const auto out = dump.get<float>(t+1,"ffn_moe_out-"+std::to_string(il),4096);
            std::memcpy(input.x + t * 4096, x.data(), 4096 * sizeof(float));
            weights.insert(weights.end(),w.begin(),w.end()); expected.insert(expected.end(),out.begin(),out.end());
            for (int j = 0; j < 8; ++j) {
                if (!blobs.count(ids[j])) blobs.emplace(ids[j],reader.blob(il,ids[j],f));
                entries[t*8+j] = {ids[j],t,t*8+j,w[j]}; cpu_entries[t*8+j] = {blobs.at(ids[j]).data(),t,t*8+j};
            }
        }
        V100Tier::Selection selected; for (const auto& b : blobs) selected.emplace_back(il,b.first);
        V100Tier tier;
        tier.open(V100Tier::find_device(), selected, [&](int l,int e,uint8_t* dst,size_t bytes) {
            if (l != il || bytes != f.blob_bytes) throw std::runtime_error("slice reader contract");
            std::memcpy(dst,blobs.at(e).data(),bytes);
        },formats);
        tier.set_timing(true);
        if (tier.slot_of(il,entries[0].expert) < 0 || tier.slot_of(-1,0) != -1) throw std::runtime_error("slot map");
        invalid_calls(tier,il,input.x,entries);
        tier.begin(il,input.x,4,entries.data(),32); tier.finish();
        std::vector<float> rows(tier.results(),tier.results()+32*4096), cpu_rows(rows.size());
        auto combined = combine(rows.data(),weights.data(),4);
        cpu.compute(f,cpu_entries.data(),32,input.x,4,cpu_rows.data(),32);
        const double oracle_err = rel(combined.data(),expected.data(),expected.size());
        const double cpu_err = rel(rows.data(),cpu_rows.data(),rows.size());
        const auto cpu_sum = combine(cpu_rows.data(),weights.data(),4);
        if (rel(cpu_sum.data(),expected.data(),expected.size()) > 1e-5) throw std::runtime_error("CpuExperts oracle sanity failed");
        worst_oracle = std::max(worst_oracle,oracle_err); worst_cpu = std::max(worst_cpu,cpu_err);
        // Check the independent Q8_1 formula for one selected expert in each layer.
        auto reference = formula(f,cpu_entries[0].blob,input.x);
        const double formula_err = rel(rows.data(),reference.data(),4096); worst_formula = std::max(worst_formula,formula_err);
        tier.begin(il,input.x,4,entries.data(),32,V100Wait::mapped_flag,V100Return::weighted_sum); tier.finish();
        worst_sum = std::max(worst_sum,rel(tier.results(),combined.data(),combined.size()));
        for (int t = 0; t < 4; ++t) {
            std::array<V100Entry,8> one{};
            for (int j=0;j<8;++j) { one[j]=entries[t*8+j]; one[j].token=0; one[j].output_slot=7-j; }
            tier.begin(il,input.x+t*4096,1,one.data(),8,V100Wait::mapped_flag); tier.finish();
            for (int j=0;j<8;++j) if (tier.output_slot(j)!=7-j) throw std::runtime_error("result slot mapping");
            worst_t1 = std::max(worst_t1,rel(tier.results(),rows.data()+t*8*4096,8*4096));
            ++checked;
        }
        // T=2/3, shuffled groups, partial remote sums, and begin lifecycle checks.
        for (int tokens : {2,3}) {
            auto shuffled=entries; std::reverse(shuffled.begin(),shuffled.begin()+tokens*8);
            tier.begin(il,input.x,tokens,shuffled.data(),tokens*8);
            bool rejected=false; try { tier.begin(il,input.x,1,entries.data(),8); } catch(const std::logic_error&) { rejected=true; }
            if (!rejected) throw std::runtime_error("busy begin accepted");
            tier.finish();
            for (int i=0;i<tokens*8;++i) if (rel(tier.results()+i*4096,rows.data()+shuffled[i].output_slot*4096,4096)!=0)
                throw std::runtime_error("T2/T3 shuffled parity");
        }
        std::array<V100Entry,2> partial{entries[6],entries[1]};
        tier.begin(il,input.x,1,partial.data(),2,V100Wait::event,V100Return::weighted_sum); tier.finish();
        std::vector<float> partial_expected(4096);
        for(int r=0;r<4096;++r) partial_expected[r]=std::fma(entries[6].weight,rows[6*4096+r],entries[1].weight*rows[4096+r]);
        worst_sum=std::max(worst_sum,rel(tier.results(),partial_expected.data(),4096));
        std::array<V100Entry,16> remote{};
        for(int t=0;t<4;++t) for(int j=0;j<4;++j) remote[t*4+j]=entries[t*8+2*j];
        tier.begin(il,input.x,4,remote.data(),16,V100Wait::event,V100Return::weighted_sum);tier.finish();
        std::vector<float> regrouped(4*4096);
        for(int t=0;t<4;++t) for(int r=0;r<4096;++r) {
            float sum=rows[(t*8+1)*4096+r]*weights[t*8+1];
            for(int j=3;j<8;j+=2) sum=std::fma(rows[(t*8+j)*4096+r],weights[t*8+j],sum);
            regrouped[t*4096+r]=sum+tier.results()[t*4096+r];
        }
        worst_regroup=std::max(worst_regroup,rel(regrouped.data(),combined.data(),combined.size()));
        std::printf("PARITY il=%d experts=%zu oracle=%.9g cpu_rows=%.9g q8_formula=%.9g\n",il,blobs.size(),oracle_err,cpu_err,formula_err);
        if (benchmark && (il==3 || il==11 || il==12)) bench(tier,il,input,entries,passes);
    }
    std::printf("SUMMARY checked=%d oracle=%.9g cpu_rows=%.9g q8_formula=%.9g sum=%.9g T1_T4=%.9g regroup=%.9g\n",
        checked,worst_oracle,worst_cpu,worst_formula,worst_sum,worst_t1,worst_regroup);
    // CPU oracle differences reflect Q8_K vs Q8_1; formula has independent accumulation.
    return worst_oracle < .1 && worst_cpu < .1 && worst_formula < .003 && worst_sum < 1e-6 && worst_t1 == 0 && worst_regroup < 1e-6;
}
// ---------------------------------------------------------------------------------------------------------------------
// GLMNEXT-26 W234 Part 2 (W233 M2): STRATA_GLM_V100_GRAPH, synthetic, no model (--graph-parity).  One V100Tier hosts
// the six format pairs of native_expert_rows, two layers per pair with the SAME expert bytes at different addresses
// and DIFFERENT clamps.  Every case runs on that one instance: graph OFF (set_graph(false)) on layer a and b, then ON on
// a and on b.  Pass: ON == OFF bitwise (memcmp) for both layers; the b job replays a's graph (captures unchanged,
// launches + 1); the two layers' outputs differ (the clamp is really read per layer from Meta::clamp).
// Matrix: begin (fp32) / begin_q8, wait event / mapped_flag (STRATA_GLM_V100_FLAG=0/1), rank_combine 0/1, T 1..4, count
// over every bucket edge (1 2 3 4 5 8 9 16 17 24 32), two entry patterns (random experts; every token the same experts
// -> entries per group = T).  Fallbacks: expert_rows and timed jobs keep the old path (counted, bitwise equal).
// S4: STRATA_GLM_V100_GRAPH=2 / x / 10 -> open throws std::invalid_argument; =1 -> ON from open.
// Bench (--bench): us per job (begin + finish, median of --passes) OFF vs ON per bucket, both waits, q8 + rank_combine.
namespace gp {
constexpr int kExp = 12;                                  // hosted experts per layer
const std::array<std::pair<int, int>, 6> kPairs = {{{22, 21}, {22, 23}, {21, 23}, {21, 21}, {16, 18}, {16, 23}}};
uint64_t mix(uint64_t x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
                           x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return x ^ (x >> 31); }
// random bytes with every block's leading f16 scale set to a small finite value (all five IQ block types start so)
void fill_blob(const V100Tier::Format& f, int pair, int e, uint8_t* dst, size_t bytes) {
    if (bytes != f.bytes) throw std::runtime_error("graph parity: blob size");
    uint64_t st = mix(uint64_t(pair) * 1000003u + uint64_t(e) * 7919u + 234);
    for (size_t i = 0; i < bytes; i += 8) {
        st = mix(st);
        std::memcpy(dst + i, &st, std::min<size_t>(8, bytes - i));
    }
    auto scales = [&](size_t from, size_t to, int type) {
        const size_t bs = ggml_get_type_traits(static_cast<ggml_type>(type))->type_size;
        for (size_t at = from; at + bs <= to; at += bs) {
            st = mix(st);
            const __half d = __float2half_rn(0.002f + 0.018f * float(st % 1000) / 1000.f);
            std::memcpy(dst + at, &d, sizeof d);
        }
    };
    scales(0, f.down_off, f.gu_type);                      // gate + up rows
    scales(f.down_off, f.bytes, f.d_type);                 // down rows
}
struct Case { int tokens = 1, count = 0; std::array<V100Entry, 32> e{}; int max_group = 0; };
// count entries over T tokens (<= 8 per token, output_slot = token * 8 + j); same = every token the same experts
Case make_case(int T, int count, bool same, uint64_t seed) {
    Case c; c.tokens = T; c.count = count;
    std::array<int, 4> per{};
    for (int i = 0; i < count; ++i) ++per[i % T];
    int n = 0; uint64_t st = mix(seed);
    std::array<int, kExp> base{};
    for (int i = 0; i < kExp; ++i) base[i] = i;
    for (int i = kExp - 1; i > 0; --i) { st = mix(st); std::swap(base[i], base[st % (i + 1)]); }
    for (int t = 0; t < T; ++t) {
        std::array<int, kExp> pick = base;
        if (!same) for (int i = kExp - 1; i > 0; --i) { st = mix(st); std::swap(pick[i], pick[st % (i + 1)]); }
        for (int j = 0; j < per[t]; ++j) {
            st = mix(st);
            c.e[n++] = {pick[j], t, t * 8 + j, 0.05f + float(st % 1000) / 1000.f};
        }
    }
    std::map<int, int> group;
    for (int i = 0; i < count; ++i) c.max_group = std::max(c.max_group, ++group[c.e[i].expert]);
    return c;
}
void quantize_rows(const float* x, int T, uint8_t* q) {   // the q8_1 rows begin_q8 takes (36 bytes per 32 values)
    for (int b = 0; b < T * 4096 / 32; ++b) {
        float amax = 0, sum = 0;
        for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(x[b * 32 + j])); sum += x[b * 32 + j]; }
        const float d = amax / 127.f;
        const __half hd = __float2half_rn(d), hs = __float2half_rn(sum);
        std::memcpy(q + b * 36, &hd, 2);
        std::memcpy(q + b * 36 + 2, &hs, 2);
        for (int j = 0; j < 32; ++j) q[b * 36 + 4 + j] = uint8_t(int8_t(amax == 0 ? 0 : std::lround(x[b * 32 + j] / d)));
    }
}
struct Runner {
    V100Tier& tier; const float* x; const uint8_t* xq;
    void run(int il, const Case& c, bool q8, V100Wait w, V100Return m, std::vector<float>& out) {
        if (q8) tier.begin_q8(il, xq, c.tokens, c.e.data(), c.count, w, m);
        else tier.begin(il, x, c.tokens, c.e.data(), c.count, w, m);
        tier.finish();
        out.assign(tier.results(), tier.results() + size_t(tier.result_rows()) * 4096);
    }
};
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
void env_checks(const std::vector<V100Tier::Format>& formats, const V100Tier::Reader& reader) {
    const V100Tier::Selection one{{3, 0}};
    for (const char* bad : {"2", "x", "10", "on", "-1"}) {
        _putenv_s("STRATA_GLM_V100_GRAPH", bad);
        V100Tier t; bool rejected = false;
        try { t.open(0, one, reader, formats); } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected || t.device() != -1) throw std::runtime_error(std::string("S4: STRATA_GLM_V100_GRAPH=") + bad + " accepted");
    }
    _putenv_s("STRATA_GLM_V100_GRAPH", "1");
    { V100Tier t; t.open(0, one, reader, formats); if (!t.graph_stats().on) throw std::runtime_error("S4: =1 not ON"); }
    _putenv_s("STRATA_GLM_V100_GRAPH", "0");
    { V100Tier t; t.open(0, one, reader, formats); if (t.graph_stats().on) throw std::runtime_error("S4: =0 not OFF"); }
    _putenv_s("STRATA_GLM_V100_GRAPH", "");
    { V100Tier t; t.open(0, one, reader, formats); if (t.graph_stats().on) throw std::runtime_error("S4: unset not OFF"); }
    std::printf("GRAPH S4 env: 2 / x / 10 / on / -1 rejected at open (invalid_argument, tier closed), 1 ON, 0 and unset OFF: PASS\n");
}
double median_us(std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int run(bool benchmark, int passes) {
    std::vector<V100Tier::Format> formats(3 + 2 * kPairs.size());
    for (size_t k = 0; k < kPairs.size(); ++k)
        for (int ab = 0; ab < 2; ++ab) {
            auto f = strata::v100_kernels::native_expert_layout(kPairs[k].first, kPairs[k].second, 4096, 2048);
            f.clamp = ab == 0 ? 0.75f + 0.25f * float(k) : 0.30f + 0.05f * float(k);   // a / b: different clamps
            formats[3 + 2 * k + ab] = f;
        }
    for (int il = 0; il < 3; ++il) formats[il] = formats[3];   // dense layers: never selected
    const V100Tier::Reader reader = [&](int il, int e, uint8_t* dst, size_t bytes) {
        fill_blob(formats[il], (il - 3) / 2, e, dst, bytes);   // layers a and b of a pair: the same bytes
    };
    env_checks(formats, reader);
    V100Tier::Selection sel;
    for (size_t il = 3; il < formats.size(); ++il) for (int e = 0; e < kExp; ++e) sel.emplace_back(int(il), e);
    V100Tier tier;
    tier.open(0, sel, reader, formats);
    std::vector<int32_t> rank(formats.size() * 288, -1);   // a valid logical rank prefix, not the slot order
    for (size_t il = 3; il < formats.size(); ++il) for (int e = 0; e < kExp; ++e) rank[il * 288 + e] = kExp - 1 - e;
    Pinned input; std::vector<uint8_t> xq(4 * 4096 / 32 * 36);
    for (int i = 0; i < 4 * 4096; ++i) input.x[i] = std::sin(float(i) * 0.37f) * 2.5f + std::cos(float(i) * 0.011f);
    quantize_rows(input.x, 4, xq.data());
    Runner R{tier, input.x, xq.data()};
    const int counts[] = {1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 32};
    long cases = 0, jobs = 0, clamp_differs = 0; std::array<long, 5> ne_seen{}; std::map<int, long> buckets;
    std::vector<float> ra, rb, ga, gb;
    for (size_t k = 0; k < kPairs.size(); ++k) {
        const int la = 3 + 2 * int(k), lb = la + 1;
        for (int q8 = 0; q8 < 2; ++q8) for (int flag = 0; flag < 2; ++flag) for (int rk = 0; rk < 2; ++rk) {
            tier.set_rank_combine(rk != 0, rank);
            const V100Wait w = flag ? V100Wait::mapped_flag : V100Wait::event;
            for (int T = 1; T <= 4; ++T) for (int count : counts) for (int same = 0; same < 2; ++same) {
                if (count > 8 * T) continue;
                const Case c = make_case(T, count, same != 0, uint64_t(k) << 32 | uint64_t(q8 * 8 + flag * 4 + rk * 2) << 16 |
                                                                     uint64_t(T * 64 + count) << 1 | uint64_t(same));
                tier.set_graph(false);
                R.run(la, c, q8, w, V100Return::weighted_sum, ra);
                R.run(lb, c, q8, w, V100Return::weighted_sum, rb);
                tier.set_graph(true);
                R.run(la, c, q8, w, V100Return::weighted_sum, ga);
                const auto s1 = tier.graph_stats();
                R.run(lb, c, q8, w, V100Return::weighted_sum, gb);
                const auto s2 = tier.graph_stats();
                jobs += 4;
                if (!same_bits(ra, ga) || !same_bits(rb, gb))
                    throw std::runtime_error("GRAPH parity: pair " + std::to_string(k) + " q8 " + std::to_string(q8) +
                        " flag " + std::to_string(flag) + " rank " + std::to_string(rk) + " T " + std::to_string(T) +
                        " count " + std::to_string(count) + " same " + std::to_string(same) + ": graph != direct");
                if (s2.captures != s1.captures || s2.launches != s1.launches + 1)
                    throw std::runtime_error("GRAPH shared replay: layer b captured its own graph (pair " + std::to_string(k) + ")");
                clamp_differs += !same_bits(ra, rb);
                ++ne_seen[c.max_group]; ++buckets[count <= 4 ? 4 : count <= 8 ? 8 : count <= 16 ? 16 : 32]; ++cases;
            }
        }
        // fallbacks: expert_rows and timed keep the old path, bitwise the same as OFF
        tier.set_rank_combine(false, rank);
        const Case c = make_case(3, 17, false, 99 + k);
        tier.set_graph(false); R.run(la, c, true, V100Wait::event, V100Return::expert_rows, ra);
        tier.set_graph(true);
        const auto f0 = tier.graph_stats();
        R.run(la, c, true, V100Wait::event, V100Return::expert_rows, ga);
        tier.set_timing(true); R.run(la, c, true, V100Wait::event, V100Return::weighted_sum, gb); tier.set_timing(false);
        tier.set_graph(false); R.run(la, c, true, V100Wait::event, V100Return::weighted_sum, rb);
        const auto f1 = tier.graph_stats();
        if (!same_bits(ra, ga) || !same_bits(rb, gb) || f1.fallbacks != f0.fallbacks + 2 || f1.launches != f0.launches)
            throw std::runtime_error("GRAPH fallback (expert_rows / timed) pair " + std::to_string(k));
        jobs += 4;
    }
    if (clamp_differs == 0) throw std::runtime_error("GRAPH: no case where the two clamps differ (the test would not see a stale clamp)");
    for (int ne = 1; ne <= 4; ++ne) if (!ne_seen[ne]) throw std::runtime_error("GRAPH: entries per group " + std::to_string(ne) + " never covered");
    const auto st = tier.graph_stats();
    std::printf("GRAPH parity: %ld cases (%ld jobs) on one V100Tier, 6 format pairs x fp32/q8 x event/flag x rank 0/1 x T 1..4 x "
                "count {1,2,3,4,5,8,9,16,17,24,32} x 2 patterns: graph == direct bitwise (memcmp) for layers a and b\n", cases, jobs);
    std::printf("GRAPH shared replay: every layer-b job replayed layer a's graph (captures %llu for %ld cases, launches %llu), "
                "clamp a != b visible in %ld cases\n", (unsigned long long) st.captures, cases,
                (unsigned long long) st.launches, clamp_differs);
    std::printf("GRAPH coverage: entries/group 1:%ld 2:%ld 3:%ld 4:%ld  buckets 4:%ld 8:%ld 16:%ld 32:%ld  fallbacks %llu "
                "(expert_rows / timed, bitwise equal)\n", ne_seen[1], ne_seen[2], ne_seen[3], ne_seen[4], buckets[4],
                buckets[8], buckets[16], buckets[32], (unsigned long long) st.fallbacks);
    if (benchmark) {
        std::printf("GRAPH_BENCH pair,T,count,bucket,wait,direct_us,graph_us,saved_us,speedup  (q8 + rank_combine, median of %d)\n", passes);
        tier.set_rank_combine(true, rank);
        struct B { int T, count; };
        const B rows[] = {{1, 1}, {1, 3}, {1, 4}, {1, 8}, {2, 8}, {2, 9}, {2, 16}, {3, 17}, {3, 24}, {4, 32}};
        for (int k : {0, 2})                              // (22, 21) and (21, 23): the Q3 pack's trunk pairs
            for (const B& b : rows) for (int flag = 0; flag < 2; ++flag) {
                const Case c = make_case(b.T, b.count, false, 777 + b.T * 100 + b.count);
                const V100Wait w = flag ? V100Wait::mapped_flag : V100Wait::event;
                double med[2];
                for (int g = 0; g < 2; ++g) {
                    tier.set_graph(g != 0);
                    std::vector<double> us;
                    for (int p = -16; p < passes; ++p) {
                        const auto t0 = Clock::now();
                        tier.begin_q8(3 + 2 * k, xq.data(), c.tokens, c.e.data(), c.count, w, V100Return::weighted_sum);
                        tier.finish();
                        if (p >= 0) us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
                    }
                    med[g] = median_us(us);
                }
                const int bucket = b.count <= 4 ? 4 : b.count <= 8 ? 8 : b.count <= 16 ? 16 : 32;
                std::printf("GRAPH_BENCH (%d,%d),%d,%d,%d,%s,%.2f,%.2f,%.2f,%.3f\n", kPairs[k].first, kPairs[k].second, b.T,
                            b.count, bucket, flag ? "flag" : "event", med[0], med[1], med[0] - med[1], med[0] / med[1]);
            }
    }
    tier.close();
    ck(cudaGetLastError());
    std::printf("GRAPH PASS (no model; V100 only)\n");
    return 0;
}
}  // namespace gp
}
int main(int argc,char** argv) {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _set_abort_behavior(0,_WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    // Before the very first CUDA call: PCI order maps nvidia-smi index 1 to V100.
    _putenv_s("CUDA_DEVICE_ORDER","PCI_BUS_ID"); _putenv_s("CUDA_VISIBLE_DEVICES","1");
#else
    setenv("CUDA_DEVICE_ORDER","PCI_BUS_ID",1); setenv("CUDA_VISIBLE_DEVICES","1",1);
#endif
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try {
        std::string pack="packs/glm53-ud-iq3xxs",dumps="/path/to/dumps/run1";
        bool benchmark=false,graph_parity=false; int passes=100,host_count=0; std::vector<int> layers;
        for(int i=1;i<argc;++i) {
            std::string arg=argv[i]; auto value=[&]() -> std::string { if(++i==argc) throw std::invalid_argument("missing value"); return argv[i]; };
            if(arg=="--pack") pack=value(); else if(arg=="--dumps") dumps=value();
            else if(arg=="--bench") benchmark=true; else if(arg=="--passes") passes=std::stoi(value());
            else if(arg=="--host") host_count=std::stoi(value());
            else if(arg=="--graph-parity") graph_parity=true;   // W234 Part 2: synthetic, no model
            else if(arg=="--layers") { std::istringstream ss(value()); std::string l; while(std::getline(ss,l,',')) layers.push_back(std::stoi(l)); }
            else throw std::invalid_argument("usage: strata-glm-v100-tier-test [--pack DIR] [--dumps DIR] [--layers 3,11,12] [--bench] [--passes 100] [--host 3300] [--graph-parity]");
        }
        if(passes<1 || passes>10000) throw std::invalid_argument("passes in 1..10000");
        if(layers.empty()) for(int il=3;il<=44;++il) layers.push_back(il);
        for(int il:layers) if(il<3 || il>44) throw std::invalid_argument("trunk MoE layers only");
        int count=0; ck(cudaGetDeviceCount(&count));
        if(count!=1) throw std::runtime_error("test must see exactly one GPU");
        cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop,0));
        if(!std::strstr(prop.name,"V100") || prop.major!=7 || prop.minor!=0) throw std::runtime_error("visible GPU is not V100; no context created");
        V100Tier::preflight(0); ck(cudaSetDevice(0));
        unsigned flags=0; ck(cudaGetDeviceFlags(&flags));
        if((flags & cudaDeviceScheduleMask)!=cudaDeviceScheduleSpin) throw std::runtime_error("V100 event wait must spin");
        std::printf("V100 ONLY: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 device=0 %s sm_70\n",prop.name);
        std::printf("device_flags=%u schedule=spin\n",flags);
        if(graph_parity) return gp::run(benchmark,passes);   // W234 Part 2 (W233 M2): no Model::open
        Model model; std::string error; if(!model.open(pack,error)) throw std::runtime_error(error);
        if(host_count) { capacity(model,host_count); return 0; }
        Dump dump(dumps);
        if(benchmark) transfer_probe(passes);
        std::printf("BENCH_CSV layer,T,k,return,wait,median_us,p99_us,input_us,compute_us,combine_us,output_us,transfer_fraction,payload_bytes,entries_per_second\n");
        return run(model,dump,layers,benchmark,passes)?0:1;
    } catch(const std::exception& e) { std::fprintf(stderr,"ERROR: %s\n",e.what()); return 2; }
}
