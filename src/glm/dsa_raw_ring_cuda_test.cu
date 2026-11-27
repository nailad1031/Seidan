// Standalone S5 local parity job. Build on CPU; execute only with GPU permission.
#include "strata/glm/dsa.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>
using namespace strata::glm;
static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
template<class T> static T* allocate(size_t n) { T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T))); return p; }
struct Cache {
    DsaCache c;
    uint16_t *key_base, *gate_base;
    static constexpr int guard = 32;
    Cache(int64_t cap, int64_t raw) {
        c.cap = cap; c.raw_cap = raw;
        c.latent = allocate<uint16_t>(size_t(cap) * kLatent);
        c.pooled = allocate<uint16_t>(size_t(cap / kPool) * kIdxDim);
        const size_t n = size_t(raw) * kIdxDim + 2 * guard;
        key_base = allocate<uint16_t>(n); gate_base = allocate<uint16_t>(n);
        c.key = key_base + guard; c.gate = gate_base + guard;
        ck(cudaMemset(c.latent, 0xa5, size_t(cap) * kLatent * 2));
        ck(cudaMemset(c.pooled, 0xa5, size_t(cap / kPool) * kIdxDim * 2));
        ck(cudaMemset(key_base, 0xa5, n * 2)); ck(cudaMemset(gate_base, 0xa5, n * 2));
    }
    ~Cache() { cudaFree(c.latent); cudaFree(c.pooled); cudaFree(key_base); cudaFree(gate_base); }
    Cache(const Cache&) = delete;
    void guards() const {
        uint16_t buf[guard];
        for (auto p : {key_base, gate_base}) for (size_t offset : {size_t(0), size_t(guard) + size_t(c.raw_cap) * kIdxDim}) {
            ck(cudaMemcpy(buf, p + offset, sizeof buf, cudaMemcpyDeviceToHost));
            for (auto v : buf) require(v == 0xa5a5, "raw guard damaged");
        }
    }
};
static void equal_device(const void* a, const void* b, size_t bytes, const char* why) {
    std::vector<unsigned char> x(bytes), y(bytes);
    ck(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    require(x == y, why);
}
static void compare(const Cache& full, const Cache& ring, int64_t pos) {
    equal_device(full.c.latent, ring.c.latent, size_t(pos) * kLatent * 2, "latent byte mismatch");
    equal_device(full.c.pooled, ring.c.pooled, size_t(pos / 4) * kIdxDim * 2, "pooled byte mismatch");
    for (int64_t i = dsa_raw_tail_begin(pos); i < pos; ++i) {
        equal_device(full.c.key + i * kIdxDim, ring.c.key + dsa_raw_address(ring.c, i) * kIdxDim,
                     kIdxDim * 2, "raw key tail mismatch");
        equal_device(full.c.gate + i * kIdxDim, ring.c.gate + dsa_raw_address(ring.c, i) * kIdxDim,
                     kIdxDim * 2, "raw gate tail mismatch");
    }
    ring.guards(); full.guards();
}
int main(int argc, char** argv) {
    if (argc != 2 || std::strcmp(argv[1], "--run") != 0) {
        std::fprintf(stderr, "GPU permission required: %s --run\n", argv[0]); return 2;
    }
    try {
        constexpr int64_t cap = 131072, R = 8256;
        require(dsa_raw_layout(cap, R, 2048, 2048).ring, "admission");
        Cache full(cap, cap), ring(cap, R), graph(cap, R);
        float *key = allocate<float>(2048 * kIdxDim), *gate = allocate<float>(2048 * kIdxDim);
        float *latent = allocate<float>(2048 * kLatent), *ape = allocate<float>(4 * kIdxDim);
        int64_t* position = allocate<int64_t>(1);
        std::vector<float> hk(2048 * kIdxDim), hg(hk.size()), hl(2048 * kLatent), ha(4 * kIdxDim);
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = float(int(i % 17) - 8) / 16;
        ck(cudaMemcpy(ape, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
        cudaStream_t stream; ck(cudaStreamCreate(&stream));
        std::map<int, cudaGraphExec_t> execs;
        auto append = [&](int64_t at, int t, int version) {
            for (int i = 0; i < t; ++i) {
                for (int d = 0; d < kIdxDim; ++d) {
                    hk[size_t(i) * kIdxDim + d] = float(int(((at + i) * 37 + d * 7 + version * 13) % 8191) - 4095) / 1024;
                    hg[size_t(i) * kIdxDim + d] = float(int(((at + i) * 19 + d * 3 + version * 17) % 127) - 63) / 32;
                }
                for (int d = 0; d < kLatent; ++d)
                    hl[size_t(i) * kLatent + d] = float(int(((at + i) * 23 + d + version * 11) % 4093) - 2046) / 512;
            }
            ck(cudaMemcpy(key, hk.data(), size_t(t) * kIdxDim * 4, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(gate, hg.data(), size_t(t) * kIdxDim * 4, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(latent, hl.data(), size_t(t) * kLatent * 4, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(position, &at, sizeof at, cudaMemcpyHostToDevice));
            dsa_append(full.c, key, gate, latent, ape, at, t, stream);
            dsa_append(ring.c, key, gate, latent, ape, at, t, stream);
            if (!execs.count(t)) {
                cudaGraph_t g;
                ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                dsa_append_graph(graph.c, key, gate, latent, ape, position, t, stream);
                ck(cudaStreamEndCapture(stream, &g));
                ck(cudaGraphInstantiate(&execs[t], g, nullptr, nullptr, 0)); ck(cudaGraphDestroy(g));
            }
            ck(cudaGraphLaunch(execs.at(t), stream));
            ck(cudaStreamSynchronize(stream)); ck(cudaGetLastError());
        };
        std::set<int64_t> positions{0,1,2,3,8255,8256,8257,16383,16384,65535,65536};
        for (int k : {1,2,7}) for (int phase = 0; phase < 4; ++phase) positions.insert(R * k + phase);
        int cases = 0;
        for (auto p : positions) for (int t : {1,2,3,32,2048}) for (int undo = 0; undo <= std::min(2,t-1); ++undo) {
            // Reset by restarting at zero without clearing raw/pooled storage.
            for (int64_t at = 0; at < p;) { const int n = int(std::min<int64_t>(2048,p-at)); append(at,n,0); at += n; }
            append(p,t,1);
            const int64_t end = p+t-undo;
            compare(full,ring,end); compare(full,graph,end);
            if (undo) { append(end,3,2); compare(full,ring,end+3); compare(full,graph,end+3); }
            append(0,1,3); append(1,2,3); append(3,1,3);
            compare(full,ring,4); compare(full,graph,4);
            ++cases;
        }
        for (const auto& e : execs) ck(cudaGraphExecDestroy(e.second));
        ck(cudaStreamDestroy(stream));
        cudaFree(key); cudaFree(gate); cudaFree(latent); cudaFree(ape); cudaFree(position);
        std::printf("S5 CUDA PASS: %d cases, ordinary/graph, F16 raw tail/pooled/latent bytes, rollback/reset and guards\n", cases);
        return cases == 252 ? 0 : 1;
    } catch (const std::exception& e) { std::fprintf(stderr, "S5 CUDA FAIL: %s\n", e.what()); return 1; }
}
