#include "strata/glm/mtp_moe.hpp"
#include "strata/glm/model.hpp"
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::glm;
namespace {
void check(cudaError_t e, const char* expr) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(e));
}
#define CK(e) check((e), #e)
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

// Pure host IEEE binary16 conversion, independent of the device implementation.
float fp16(uint16_t h) {
    const int exp = (h >> 10) & 31, mant = h & 1023;
    const float a = exp == 0 ? std::ldexp(float(mant), -24) :
        exp == 31 ? (mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity()) :
        std::ldexp(float(1024 + mant), exp - 25);
    return h & 0x8000 ? -a : a;
}
// Host ports of ggml-quants.c dequantize_row_q2_K/dequantize_row_q3_K.
// Q3 scales are unpacked as four uint32 words, unlike the device indexing formula.
void dequantize(const uint8_t* raw, int type, float* y, int n) {
    for (int b = 0; b < n / 256; ++b) {
        if (type == 10) {
            block_q2_K a; std::memcpy(&a, raw + b * sizeof(a), sizeof(a));
            const float d = fp16(a.data.data.d), dm = fp16(a.data.data.dmin);
            int is = 0;
            for (int half = 0; half < 2; ++half)
                for (int j = 0; j < 4; ++j)
                    for (int part = 0; part < 2; ++part) {
                        const int sc = a.scales[is++];
                        const float dl = d * (sc & 15), ml = dm * (sc >> 4);
                        for (int l = 0; l < 16; ++l)
                            *y++ = dl * ((a.qs[half * 32 + part * 16 + l] >> (2*j)) & 3) - ml;
                    }
        } else {
            block_q3_K a; std::memcpy(&a, raw + b * sizeof(a), sizeof(a));
            uint32_t aux[4]{}; std::memcpy(aux, a.scales, 12);
            const uint32_t tmp = aux[2], m1 = 0x03030303, m2 = 0x0f0f0f0f;
            aux[2] = ((aux[0] >> 4) & m2) | (((tmp >> 4) & m1) << 4);
            aux[3] = ((aux[1] >> 4) & m2) | (((tmp >> 6) & m1) << 4);
            aux[0] = (aux[0] & m2) | (((tmp >> 0) & m1) << 4);
            aux[1] = (aux[1] & m2) | (((tmp >> 2) & m1) << 4);
            const auto* scales = reinterpret_cast<const int8_t*>(aux);
            int is = 0;
            for (int half = 0; half < 2; ++half)
                for (int j = 0; j < 4; ++j)
                    for (int part = 0; part < 2; ++part) {
                        const float dl = fp16(a.d) * (scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int q = (a.qs[half*32 + part*16+l] >> (2*j)) & 3;
                            const int sub = a.hmask[part*16+l] & (1 << (half*4+j)) ? 0 : 4;
                            *y++ = dl * (q - sub);
                        }
                    }
        }
    }
}
size_t row_bytes(int type, int n) { return size_t(n / 256) * (type == 10 ? 84 : 110); }

std::vector<double> reference(const MtpExperts& E, const std::vector<float>& x,
                              const std::vector<int32_t>& ids, const std::vector<float>& w, float limit, int T) {
    std::vector<double> y(size_t(T)*E.n_embd, 0), h(E.n_ff);
    std::vector<float> row(std::max(E.n_ff, E.n_embd));
    const size_t gu_stride = row_bytes(E.gu_type, E.n_embd), d_stride = row_bytes(E.d_type, E.n_ff);
    for (int t = 0; t < T; ++t) for (int k = 0; k < 8; ++k) {
        const auto* blob = E.base + size_t(ids[t*8+k])*E.blob;
        for (int r = 0; r < E.n_ff; ++r) {
            dequantize(blob + r*gu_stride, E.gu_type, row.data(), E.n_embd);
            double g = 0, u = 0;
            for (int c = 0; c < E.n_embd; ++c) g += double(row[c])*x[size_t(t)*E.n_embd+c];
            dequantize(blob + E.up_off + r*gu_stride, E.gu_type, row.data(), E.n_embd);
            for (int c = 0; c < E.n_embd; ++c) u += double(row[c])*x[size_t(t)*E.n_embd+c];
            g = std::min(g, double(limit)); u = std::clamp(u, -double(limit), double(limit));
            h[r] = g / (1 + std::exp(-g)) * u;
        }
        for (int r = 0; r < E.n_embd; ++r) {
            dequantize(blob + E.down_off + r*d_stride, E.d_type, row.data(), E.n_ff);
            double v = 0;
            for (int c = 0; c < E.n_ff; ++c) v += double(row[c])*h[c];
            y[size_t(t)*E.n_embd+r] += double(w[t*8+k])*v;
        }
    }
    return y;
}

constexpr size_t budget = 4000000000ULL;
size_t allocated = 0, peak = 0;
struct Device {
    void* p = nullptr; size_t bytes;
    explicit Device(size_t n) : bytes(n) {
        require(allocated + n < budget, "test would exceed 4 GB VRAM budget");
        CK(cudaMalloc(&p, n)); allocated += n; peak = std::max(peak, allocated);
    }
    ~Device() { if (p) { cudaFree(p); allocated -= bytes; } }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    template<class U> U* as() const { return static_cast<U*>(p); }
};
// Read 256 MiB through L2 before an individual timing interval. The checksum
// keeps every load live. Flush time is excluded from the recorded kernel time.
__global__ void flush_l2(const uint32_t* data, uint32_t* checksums, size_t n) {
    uint32_t sum = 0;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t i = tid; i < n; i += size_t(gridDim.x)*blockDim.x) sum += __ldcg(data+i);
    checksums[tid] = sum;
}
void compare(const std::vector<float>& got, const std::vector<double>& ref, const char* name, int T) {
    double err = 0, mag = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]) && std::isfinite(ref[i]), "nonfinite output");
        err = std::max(err, std::abs(double(got[i])-ref[i])); mag = std::max(mag, std::abs(ref[i]));
    }
    const double rel = err / std::max(mag, 1e-30);
    std::printf("%s T=%d max_abs=%.8g max_relative=%.8g\n", name, T, err, rel);
    require(rel < 3e-5, "max relative error exceeds 3e-5");
}

void run(const MtpExperts& host, MtpExperts gpu, int experts, int T, float limit,
         cudaStream_t stream, std::mt19937& rng, bool timing, bool repeat = false) {
    std::normal_distribution<float> normal(0, 1);
    std::uniform_int_distribution<int> expert(0, experts-1);
    std::uniform_real_distribution<float> weight(0.1f, 1);
    std::vector<float> x(size_t(T)*host.n_embd), w(T*8), got(x.size());
    std::vector<int32_t> ids(T*8);
    for (auto& v : x) v = normal(rng);
    for (int t = 0; t < T; ++t) {
        float sum = 0;
        for (int k = 0; k < 8; ++k) { ids[t*8+k] = expert(rng); sum += (w[t*8+k] = weight(rng)); }
        for (int k = 0; k < 8; ++k) w[t*8+k] *= 2.5f/sum;
    }
    ids[0] = 0; ids[1] = experts-1; ids[2] = ids[1]; // boundaries and duplicate routes
    if (repeat) for (int t = 1; t < T; ++t) {
        std::copy_n(x.begin(), host.n_embd, x.begin()+size_t(t)*host.n_embd);
        std::copy_n(ids.begin(), 8, ids.begin()+t*8); std::copy_n(w.begin(), 8, w.begin()+t*8);
    }
    Device dx(x.size()*4), dy(x.size()*4), di(ids.size()*4), dw(w.size()*4), scratch(mtp_moe_scratch_bytes(T));
    CK(cudaMemcpyAsync(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(di.p, ids.data(), di.bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(dw.p, w.data(), dw.bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaMemsetAsync(dy.p, 0xff, dy.bytes, stream));
    auto launch = [&] { mtp_moe(gpu, dx.as<float>(), di.as<int32_t>(), dw.as<float>(), limit,
                               dy.as<float>(), T, scratch.p, stream); };
    launch(); CK(cudaGetLastError());
    CK(cudaMemcpyAsync(got.data(), dy.p, dy.bytes, cudaMemcpyDeviceToHost, stream)); CK(cudaStreamSynchronize(stream));
    auto ref = reference(host, x, ids, w, limit, repeat ? 1 : T);
    if (repeat) { const auto first = ref; for (int t = 1; t < T; ++t) ref.insert(ref.end(), first.begin(), first.end()); }
    char name[100]; std::snprintf(name, sizeof(name), "Q%d_K/Q%d_K clamp=%g", gpu.gu_type-8, gpu.d_type-8, limit);
    compare(got, ref, name, T);
    {   // W8-VRAM: mtp_moe_blobs over a scattered copy of the blobs (reverse order, a gap between) is bitwise mtp_moe
        // only the experts the routes use (the model case has 288 blobs of 8.7 MB: the test's 4 GB budget)
        const size_t stride = (gpu.blob + 511) / 256 * 256;
        std::vector<int> used(ids.begin(), ids.end());
        std::sort(used.begin(), used.end()); used.erase(std::unique(used.begin(), used.end()), used.end());
        Device scattered(stride * used.size());
        auto place = [&](int e) {                         // reverse order of the used list
            const size_t k = size_t(std::lower_bound(used.begin(), used.end(), e) - used.begin());
            return scattered.as<uint8_t>() + (used.size() - 1 - k) * stride;
        };
        for (int e : used)
            CK(cudaMemcpyAsync(place(e), gpu.base + size_t(e)*gpu.blob, gpu.blob, cudaMemcpyDeviceToDevice, stream));
        std::vector<uint64_t> addr(ids.size());
        for (size_t r = 0; r < ids.size(); ++r) addr[r] = uint64_t(uintptr_t(place(ids[r])));
        Device da(addr.size()*8), dy2(dy.bytes);
        CK(cudaMemcpyAsync(da.p, addr.data(), da.bytes, cudaMemcpyHostToDevice, stream));
        CK(cudaMemsetAsync(dy2.p, 0xff, dy2.bytes, stream));
        mtp_moe_blobs(gpu, da.as<uint64_t>(), dx.as<float>(), dw.as<float>(), limit, dy2.as<float>(), T, scratch.p, stream);
        CK(cudaGetLastError());
        std::vector<float> got2(got.size());
        CK(cudaMemcpyAsync(got2.data(), dy2.p, dy2.bytes, cudaMemcpyDeviceToHost, stream)); CK(cudaStreamSynchronize(stream));
        require(std::memcmp(got2.data(), got.data(), got.size()*sizeof(float)) == 0, "mtp_moe_blobs is not bitwise mtp_moe");
        std::printf("%s T=%d mtp_moe_blobs bitwise equal to mtp_moe\n", name, T);
    }

    // Capture all three launches, then change device routing AFTER capture.
    // Replay must use the new ids/weights, not any host-resolved expert pointers.
    cudaGraph_t graph; cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); launch();
    CK(cudaStreamEndCapture(stream, &graph)); CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    if (!repeat) {
        for (auto& id : ids) id = (id + 1) % experts;
        for (auto& v : w) v *= 0.7f;
        CK(cudaMemcpyAsync(di.p, ids.data(), di.bytes, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(dw.p, w.data(), dw.bytes, cudaMemcpyHostToDevice, stream));
        ref = reference(host, x, ids, w, limit, T);
    }
    CK(cudaMemsetAsync(dy.p, 0xff, dy.bytes, stream)); CK(cudaGraphLaunch(exec, stream));
    CK(cudaMemcpyAsync(got.data(), dy.p, dy.bytes, cudaMemcpyDeviceToHost, stream)); CK(cudaStreamSynchronize(stream));
    compare(got, ref, "graph replay (updated device routes)", T);
    if (timing) {
        for (int i = 0; i < 10; ++i) CK(cudaGraphLaunch(exec, stream));
        cudaEvent_t start, stop; CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
        std::vector<float> times;
        for (int batch = 0; batch < 5; ++batch) {
            CK(cudaEventRecord(start, stream));
            for (int i = 0; i < 100; ++i) CK(cudaGraphLaunch(exec, stream));
            CK(cudaEventRecord(stop, stream)); CK(cudaEventSynchronize(stop));
            float ms; CK(cudaEventElapsedTime(&ms, start, stop)); times.push_back(ms/100);
        }
        std::sort(times.begin(), times.end());
        std::printf("timing T=%d graph: min=%.6f median=%.6f max=%.6f ms/call, median=%.6f ms/token\n",
                    T, times.front(), times[2], times.back(), times[2]/T);
        Device eviction(size_t(256)*1024*1024), checksums(1024*256*sizeof(uint32_t));
        CK(cudaMemsetAsync(eviction.p, 0xa5, eviction.bytes, stream));
        times.clear();
        for (int i = 0; i < 20; ++i) {
            flush_l2<<<1024,256,0,stream>>>(eviction.as<uint32_t>(), checksums.as<uint32_t>(), eviction.bytes/4);
            CK(cudaGetLastError()); CK(cudaEventRecord(start, stream)); CK(cudaGraphLaunch(exec, stream));
            CK(cudaEventRecord(stop, stream)); CK(cudaEventSynchronize(stop));
            float ms; CK(cudaEventElapsedTime(&ms, start, stop)); times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        std::printf("timing T=%d graph after 256 MiB L2 sweep: min=%.6f median=%.6f max=%.6f ms/call, median=%.6f ms/token\n",
                    T, times.front(), times[10], times.back(), times[10]/T);
        CK(cudaEventDestroy(start)); CK(cudaEventDestroy(stop));
    }
    // The complete x read precedes combine, so the public x == y contract is safe.
    if (!repeat) {
        CK(cudaMemcpyAsync(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice, stream));
        mtp_moe(gpu, dx.as<float>(), di.as<int32_t>(), dw.as<float>(), limit, dx.as<float>(), T, scratch.p, stream);
        CK(cudaGetLastError()); CK(cudaMemcpyAsync(got.data(), dx.p, dx.bytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream)); compare(got, ref, "x == y", T);
    }
    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph));
}

void synthetic(cudaStream_t stream, std::mt19937& rng) {
    for (int gu : {10,11}) for (int down : {10,11}) {
        MtpExperts h{}; h.n_embd = h.n_ff = 256; h.gu_type = gu; h.d_type = down;
        h.up_off = row_bytes(gu,256)*256; h.down_off = 2*h.up_off;
        h.blob = h.down_off + row_bytes(down,256)*256;
        std::vector<uint8_t> data(4*h.blob);
        for (auto& b : data) b = uint8_t(rng());
        // Random packed bits/scales with finite exact binary16 super-block scales.
        for (int e = 0; e < 4; ++e) for (int role = 0; role < 3; ++role) {
            const int type = role == 2 ? down : gu;
            const size_t offset = role == 0 ? 0 : role == 1 ? h.up_off : h.down_off;
            const size_t block = type == 10 ? 84 : 110;
            for (int r = 0; r < 256; ++r) {
                uint8_t* p = data.data()+e*h.blob+offset+r*block;
                const uint16_t d = 0x1800, dm = 0x1400;
                std::memcpy(p+(type == 10 ? 80 : 108), &d, 2);
                if (type == 10) std::memcpy(p+82, &dm, 2);
            }
        }
        h.base = data.data(); Device weights(data.size());
        CK(cudaMemcpy(weights.p, data.data(), data.size(), cudaMemcpyHostToDevice));
        auto gpu = h; gpu.base = weights.as<uint8_t>();
        for (float limit : {0.f, 0.01f, 6.f, std::numeric_limits<float>::infinity()})
            run(h, gpu, 4, 7, limit, stream, rng, false);
        if (gu == 11 && down == 10) run(h, gpu, 4, 1152, 6.f, stream, rng, false, true);
    }
}
} // namespace

int main(int argc, char** argv) try {
    int count; CK(cudaGetDeviceCount(&count)); int device = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, i));
        if (p.major == 12 && p.minor == 0) { device = i; break; }
    }
    require(device >= 0, "no compute capability 12.0 GPU; refusing fallback to V100");
    CK(cudaSetDevice(device)); cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, device));
    std::printf("device %d: %s sm_%d%d; allocation budget <4 GB\n", device, prop.name, prop.major, prop.minor);
    cudaStream_t stream; CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::mt19937 rng(530);
    require(mtp_moe_scratch_bytes(0) == 0, "T=0 scratch");
    mtp_moe({}, nullptr, nullptr, nullptr, 0, nullptr, 0, nullptr, stream);
    bool invalid = false; try { mtp_moe_scratch_bytes(1153); } catch (const std::invalid_argument&) { invalid = true; }
    require(invalid, "invalid T must throw");
    synthetic(stream, rng);
    if (argc > 1 && std::string(argv[1]) == "--synthetic-only") {
        CK(cudaStreamDestroy(stream)); std::printf("PASS synthetic; peak tracked VRAM=%zu bytes\n", peak); return 0;
    }
    Model model; std::string err;
    const bool opened = model.open(argc > 1 ? argv[1] : "packs/glm53-ud-iq3xxs", err);
    require(opened, err.c_str());
    const auto *gate = model.expert_role(45, Role::gate), *up = model.expert_role(45, Role::up),
               *down = model.expert_role(45, Role::down);
    require(gate && up && down, "missing MTP expert roles");
    require(gate->type == up->type && gate->slice_bytes == up->slice_bytes, "gate/up mismatch");
    require(gate->type == 10 && down->type == 11, "pack must contain Q2_K gate/up and Q3_K down");
    MtpExperts h{}; h.gu_type = gate->type; h.d_type = down->type;
    h.n_embd = int(model.hparams.embedding_length); h.n_ff = int(model.hparams.expert_feed_forward_length);
    h.up_off = gate->slice_bytes; h.down_off = h.up_off + up->slice_bytes; h.blob = h.down_off + down->slice_bytes;
    require(h.n_embd == 4096 && h.n_ff == 2048 && model.hparams.expert_count == 288, "unexpected MTP dimensions");
    const size_t bytes = h.blob * size_t(model.hparams.expert_count);
    std::vector<uint8_t> blobs(bytes); Device weights(bytes);
    std::vector<std::ifstream> shards;
    for (const auto& path : model.shard_paths()) { shards.emplace_back(path, std::ios::binary); require(bool(shards.back()), "cannot open shard"); }
    const auto start = std::chrono::steady_clock::now();
    for (int e = 0; e < 288; ++e) {
        for (Role role : {Role::gate, Role::up, Role::down}) {
            const auto slice = model.expert_slice(45, role, e);
            const size_t offset = role == Role::gate ? 0 : role == Role::up ? h.up_off : h.down_off;
            auto& f = shards.at(slice.shard); f.seekg(std::streamoff(slice.offset));
            f.read(reinterpret_cast<char*>(blobs.data()+size_t(e)*h.blob+offset), std::streamsize(slice.bytes));
            require(bool(f), "short expert shard read");
        }
    }
    CK(cudaMemcpy(weights.p, blobs.data(), bytes, cudaMemcpyHostToDevice));
    std::printf("loaded all 288 MTP experts: blob=%zu up_off=%zu down_off=%zu total=%zu bytes in %.3f s\n",
                h.blob, h.up_off, h.down_off, bytes, std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    h.base = blobs.data(); auto gpu = h; gpu.base = weights.as<uint8_t>();
    const float limit = float(model.hparams.swiglu_clamp_exp.at(45));
    for (int T : {1,2,7}) run(h, gpu, 288, T, limit, stream, rng, T <= 2);
    CK(cudaStreamDestroy(stream));
    std::printf("PASS; peak tracked VRAM=%zu bytes (%.3f GiB); relative = max_abs_error/max_abs_reference\n",
                peak, double(peak)/(1024*1024*1024));
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
