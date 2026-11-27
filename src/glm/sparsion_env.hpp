#pragma once
// Seidan environment variable lookup and update helpers.
// Prefers SEIDAN_<suffix> (and SEIDAN_MTP_TRACE for GLM_MTP_TRACE),
// falling back to SPARSION_<suffix>, then legacy STRATA_GLM_<suffix> / GLM_MTP_TRACE
// for full backward compatibility.

#include <cstdlib>
#include <cstring>
#include <string>

namespace sparsion {

inline const char* getenv_prefixed(const char* name) {
    if (!name || !*name) return nullptr;
    if (std::strncmp(name, "STRATA_GLM_", 11) == 0) {
        const char* suffix = name + 11;
        std::string tl = "SEIDAN_";
        tl += suffix;
        if (const char* v = std::getenv(tl.c_str())) return v;
        std::string sp = "SPARSION_";
        sp += suffix;
        if (const char* v = std::getenv(sp.c_str())) return v;
    } else if (std::strcmp(name, "GLM_MTP_TRACE") == 0) {
        if (const char* v = std::getenv("SEIDAN_MTP_TRACE")) return v;
        if (const char* v = std::getenv("SPARSION_MTP_TRACE")) return v;
    }
    return std::getenv(name);
}

inline void set_env_prefixed(const char* name, const char* value) {
    if (!name || !*name) return;
    auto put = [](const char* k, const char* v) {
#ifdef _WIN32
        _putenv_s(k, v ? v : "");
#else
        setenv(k, v ? v : "", 1);
#endif
    };
    put(name, value);
    if (std::strncmp(name, "STRATA_GLM_", 11) == 0) {
        const char* suffix = name + 11;
        std::string tl = "SEIDAN_";
        tl += suffix;
        put(tl.c_str(), value);
        std::string sp = "SPARSION_";
        sp += suffix;
        put(sp.c_str(), value);
    } else if (std::strcmp(name, "GLM_MTP_TRACE") == 0) {
        put("SEIDAN_MTP_TRACE", value);
        put("SPARSION_MTP_TRACE", value);
    }
}

}  // namespace sparsion
