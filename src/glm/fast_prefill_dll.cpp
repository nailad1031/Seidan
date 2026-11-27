// src/glm/fast_prefill_dll.cpp - see fast_prefill_dll.hpp.  The OS side of the DLL loader (GLMNEXT-26 gamma0, opt-in):
// nothing here runs unless EngineOptions::fast_prefill.dll_path is set.
#include "fast_prefill_dll.hpp"

#include "strata/glm/prefix_image.hpp"   // PrefixSha256, prefix_detail::open_file

#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::glm {

namespace {

// GLMNEXT-83 WP2: the OS error of this thread's last failed LoadLibraryW, read right after the call (before any other
// call can overwrite GetLastError) and returned by FastDllLoader::last_load_error.
thread_local int t_last_load_error = 0;

bool sha256_file(const std::string& path, std::string& hex, std::string& err) {
    std::FILE* f = prefix_detail::open_file(path, "rb");
    if (!f) { err = "cannot open the file"; return false; }
    PrefixSha256 h;
    std::vector<uint8_t> buf(size_t(1) << 20);
    for (;;) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), f);
        if (n) h.update(buf.data(), n);
        if (n < buf.size()) break;
    }
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) { err = "read error"; return false; }
    hex = h.hex();
    return true;
}

}  // namespace

FastDllLoader fast_dll_system_loader() {
    FastDllLoader L;
    L.file_sha256 = sha256_file;
    // GLMNEXT-83 WP2: classify a failed hash (dll_missing / dll_unreadable) and a failed load (os_error)
    L.exists = [](const std::string& path) -> bool {
        std::error_code ec;
        const bool there = std::filesystem::exists(std::filesystem::path(path), ec);
        return ec ? true : there;                       // an error asking: not "missing" (the hard side)
    };
    L.last_load_error = []() -> int { return t_last_load_error; };
#ifdef _WIN32
    L.load = [](const std::string& path, std::string& err) -> void* {
        t_last_load_error = 0;
        std::wstring wide;
        try { wide = std::filesystem::path(path).wstring(); }      // the ANSI code page, as every other path here
        catch (const std::exception& e) { err = std::string("path: ") + e.what(); return nullptr; }
        // The plain search order (the exe's directory, system, PATH) resolves the DLL's own import cublasLt64_12.dll the
        // way the serve resolves cudart64_12.dll (W134 sec.5-3).
        HMODULE m = LoadLibraryW(wide.c_str());
        if (!m) {
            const unsigned long e = static_cast<unsigned long>(GetLastError());
            t_last_load_error = static_cast<int>(e);
            err = "LoadLibraryW error " + std::to_string(e);
            return nullptr;
        }
        return reinterpret_cast<void*>(m);
    };
    L.symbol = [](void* module, const char* name) -> void* {
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(module), name));
    };
#else
    L.load = [](const std::string&, std::string& err) -> void* { err = "the fast prefill DLL is Windows only"; return nullptr; };
    L.symbol = [](void*, const char*) -> void* { return nullptr; };
#endif
    return L;
}

}  // namespace strata::glm
