// Untimed, first-T2 NextN draft diagnostic; no weights, replay or device allocation.
#pragma once
#include <cuda_runtime.h>
#include "sparsion_env.hpp"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::glm::detail {
class MtpDraftCapture {
    bool done_ = false, failed_ = false; // engine-lifetime latch, deliberately survives Sequence/Engine reset
    static constexpr size_t hidden_count = 2 * 4096, logits_count = 154880;
    static constexpr size_t hidden_bytes = hidden_count * sizeof(float);
    static constexpr size_t logits_bytes = logits_count * sizeof(float);
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "capture requires IEEE float32");
    static_assert(80 + hidden_bytes + logits_bytes < 1024 * 1024, "capture exceeds 1 MiB");

    static void cuda_check(cudaError_t result) {
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    }
#ifdef _WIN32
    static void validate_path(const char* file) {
        const size_t n = std::strlen(file);
        if (!n || n > 240) throw std::runtime_error("FILE requires 1..240 ASCII bytes");
        for (size_t i = 0; i < n; ++i) {
            const unsigned char c = static_cast<unsigned char>(file[i]);
            if (c < 32 || c > 126 || (c == ':' && i != 1))
                throw std::runtime_error("FILE requires printable ASCII without alternate data streams");
        }
        if (n >= 4 && file[0] == '\\' && file[1] == '\\' && (file[2] == '?' || file[2] == '.'))
            throw std::runtime_error("FILE device/extended namespaces are not supported");
        const std::filesystem::path path(file);
        if (!path.is_absolute() || path.filename().empty() ||
            !std::filesystem::is_directory(path.parent_path()) || std::filesystem::exists(path))
            throw std::runtime_error("FILE must be a new absolute file with an existing parent");
        auto name = path.filename().string();
        name.resize(name.find('.') == std::string::npos ? name.size() : name.find('.'));
        while (!name.empty() && name.back() == ' ') name.pop_back();
        for (char& c : name) if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
        if (name == "CON" || name == "PRN" || name == "AUX" || name == "NUL" || name == "CLOCK$" ||
            (name.size() == 4 && (name.compare(0,3,"COM") == 0 || name.compare(0,3,"LPT") == 0) &&
             name[3] >= '0' && name[3] <= '9'))
            throw std::runtime_error("FILE reserved device name is not supported");
    }
    struct File {
        const char* path;
        HANDLE handle = INVALID_HANDLE_VALUE;
        bool complete = false;
        explicit File(const char* p) : path(p) {
            handle = CreateFileA(path, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot exclusively create FILE");
        }
        ~File() {
            if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
            if (!complete) DeleteFileA(path); // only an exclusively created file is owned here
        }
        void write(const void* data, size_t bytes) {
            DWORD written = 0;
            if (!WriteFile(handle, data, DWORD(bytes), &written, nullptr) || written != bytes)
                throw std::runtime_error("cannot write FILE");
        }
        void finish() {
            if (!FlushFileBuffers(handle)) throw std::runtime_error("cannot flush FILE");
            if (!CloseHandle(handle)) throw std::runtime_error("cannot close FILE");
            handle = INVALID_HANDLE_VALUE; complete = true;
        }
    };
#endif
public:
    // Caller selects text want && T==2 after the existing head sync, argmax and probability reduction.
    bool capture(int64_t start, const int32_t* tok, bool active_gate, int32_t draft, float probability,
                 const float* hidden, const std::vector<float>& logits, cudaStream_t stream,
                 uint64_t& d2h, std::string& broken, std::string& err) {
        if (failed_) { err = broken; return false; }
        if (done_) return true;
        const char* file = sparsion::getenv_prefixed("STRATA_GLM_MTP_DRAFT_CAPTURE_FILE");
        if (!file) { done_ = true; return true; } // absence is latched; no later environment polling
        done_ = true; // errors, success and reset cannot cause a second attempt
        try {
            const char* untimed = sparsion::getenv_prefixed("STRATA_GLM_MTP_DRAFT_CAPTURE_UNTIMED");
            if (!untimed || std::strcmp(untimed, "1") != 0)
                throw std::runtime_error("capture requires UNTIMED=1");
#ifndef _WIN32
            throw std::runtime_error("capture writer currently requires Windows");
#else
            validate_path(file);
            const uint32_t endian = 0x01020304;
            if (*reinterpret_cast<const unsigned char*>(&endian) != 4)
                throw std::runtime_error("capture requires little-endian host");
            if (start < 0 || !tok || !hidden || logits.size() != logits_count ||
                tok[0] < 0 || tok[0] >= int32_t(logits_count) || tok[1] < 0 || tok[1] >= int32_t(logits_count) ||
                draft < 0 || draft >= int32_t(logits_count) || !std::isfinite(probability) ||
                probability < 0 || probability > 1)
                throw std::runtime_error("invalid fixed geometry, position, tokens or draft probability");
            for (float v : logits) if (!std::isfinite(v)) throw std::runtime_error("non-finite draft logits");
            std::unique_ptr<float[]> input(new float[hidden_count]);
            struct Drain {
                cudaStream_t stream; bool pending = false;
                ~Drain() { if (pending) cudaStreamSynchronize(stream); }
            } drain{stream}; // destroys before input, including exceptions after queuing a copy
            drain.pending = true;
            cuda_check(cudaMemcpyAsync(input.get(), hidden, hidden_bytes, cudaMemcpyDeviceToHost, stream));
            d2h += hidden_bytes;
            cuda_check(cudaStreamSynchronize(stream));
            drain.pending = false;
            for (size_t i = 0; i < hidden_count; ++i)
                if (!std::isfinite(input[i])) throw std::runtime_error("non-finite hidden input");
            uint32_t probability_bits = 0;
            std::memcpy(&probability_bits, &probability, sizeof(probability_bits));
            const uint64_t position = uint64_t(start);
            // 80-byte fixed header includes both tokens; payload is raw hidden rows and complete host logits.
            const char magic[8] = {'M','T','P','D','R','F','1',0};
            const uint32_t header[18] = {1, endian, 80, 2, 4096, uint32_t(logits_count),
                active_gate ? 1u : 0u, uint32_t(draft), uint32_t(position), uint32_t(position >> 32),
                probability_bits, uint32_t(hidden_count), uint32_t(logits_count),
                uint32_t(hidden_bytes), uint32_t(logits_bytes), 0, uint32_t(tok[0]), uint32_t(tok[1])};
            File output(file); // CREATE_NEW also closes the exists-check/create race
            if (GetFileType(output.handle) != FILE_TYPE_DISK) throw std::runtime_error("FILE must be a disk file");
            output.write(magic, sizeof(magic)); output.write(header, sizeof(header));
           output.write(input.get(), hidden_bytes); output.write(logits.data(), logits_bytes);
            output.finish();
            return true;
#endif
        } catch (const std::exception& failure) {
            failed_ = true; broken = std::string("MTP draft capture: ") + failure.what(); err = broken;
            return false; // existing caller reset/drain and broken-context guard; never retry after cache mutation
        }
    }
};
} // namespace strata::glm::detail
