// src/glm/test_util.hpp - shared helpers of the GLM parity tests: the oracle dump index, the exported test weights,
// device upload/download and the error measure.  Header-only, test code only.
#pragma once

#include <cuda_runtime.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace strata::glm::test {

#define GLM_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(2); } } while (0)

inline std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot read %s\n", p.c_str()); std::exit(2); }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

/// The oracle's index.tsv: (step, tensor name) -> file.  design/oracle.md.
struct Dump {
    std::string dir;
    std::map<std::pair<int, std::string>, std::string> file;
    explicit Dump(const std::string& d) : dir(d) {
        std::ifstream f(d + "/index.tsv");
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string c[8];
            for (auto& x : c) std::getline(ss, x, '\t');
            file[{std::stoi(c[0]), c[1]}] = c[7];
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

/// A tensor written by ref/glm/export_test_weights.py (raw payload bytes).
template <class T> std::vector<T> weight(const std::string& dir, const std::string& name) {
    auto raw = read_file(dir + "/" + name + ".bin");
    std::vector<T> v(raw.size() / sizeof(T));
    std::memcpy(v.data(), raw.data(), raw.size());
    return v;
}

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    GLM_CK(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
    GLM_CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> void put(T* d, const std::vector<T>& h) {
    GLM_CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    GLM_CK(cudaDeviceSynchronize());
    GLM_CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T> T* alloc(size_t n) {
    T* d = nullptr;
    GLM_CK(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(T)));
    GLM_CK(cudaMemset(d, 0, std::max<size_t>(1, n) * sizeof(T)));
    return d;
}

/// max |a-b| / max |b| over the first min(a, b) elements
inline double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 1e-30;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) { d = std::max(d, (double) std::fabs(a[i] - b[i])); m = std::max(m, (double) std::fabs(b[i])); }
    return d / m;
}

struct Worst {
    std::map<std::string, double> v;
    void note(const std::string& k, double e) { v[k] = std::max(v[k], e); }
    /// prints every entry against its limit (default 1e-4); returns true when all pass
    bool report(const std::map<std::string, double>& limit) const {
        bool ok = true;
        for (auto& [k, e] : v) {
            const double lim = limit.count(k) ? limit.at(k) : 1e-4;
            ok = ok && e <= lim;
            std::printf("  %-26s worst rel %.3e  (limit %.0e) %s\n", k.c_str(), e, lim, e <= lim ? "ok" : "FAIL");
        }
        return ok;
    }
};

inline std::string L(const char* n, int il) { return std::string(n) + "-" + std::to_string(il); }

/// A crashing test must fail at once, not wait behind a Windows error dialog for someone to close it.
inline void no_error_dialogs() {
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#endif
}

inline void print_device() {
    no_error_dialogs();
    if (const char* d = std::getenv("STRATA_GLM_TEST_DEVICE")) GLM_CK(cudaSetDevice(std::atoi(d)));
    int dev = 0;
    GLM_CK(cudaGetDevice(&dev));
    cudaDeviceProp p{};
    GLM_CK(cudaGetDeviceProperties(&p, dev));
    std::printf("device %d: %s (sm_%d%d)\n", dev, p.name, p.major, p.minor);
}

}  // namespace strata::glm::test
