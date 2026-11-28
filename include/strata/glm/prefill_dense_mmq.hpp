#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

namespace strata::glm {

enum class PrefillMmqSource { Default, Env, Explicit, Switch };

inline const char* prefill_mmq_source_name(PrefillMmqSource source) noexcept {
    switch (source) {
        case PrefillMmqSource::Default: return "default";
        case PrefillMmqSource::Env: return "env";
        case PrefillMmqSource::Explicit: return "explicit";
        case PrefillMmqSource::Switch: return "switch";
    }
    return "default";
}

struct PrefillMmqResolveInput {
    bool default_on = false;
    std::optional<bool> explicit_request;
    bool from_switch = false;
    const char* env_value = nullptr;
    const char* env_name = nullptr;
    bool validate_requested = false;
    int cc_major = 0;
    int cc_minor = 0;
    bool extra_requirement_ok = true;
    const char* extra_requirement_reason = nullptr;
};

struct PrefillMmqResolution {
    bool requested = false;
    bool effective = false;
    bool validate_effective = false;
    PrefillMmqSource source = PrefillMmqSource::Default;
    std::string env_name;
    const char* reason = "requested_off";
};

// Prompt-only adapter for raw GGUF Q6_K/Q8_0 rows (and Q5_K, GLM53FLASH-87). Owns reusable packed activations.
class PrefillDenseMmq {
public:
    // GGML MMQ prefill adapters are validated and enabled strictly on sm_120 (CC 12.0).
    static constexpr bool supports_cc(int major, int minor) noexcept { return major == 12 && minor == 0; }
    // Raw weight rows have no K padding; the upstream Q6_K/Q8_0 VRAM tile reads 256 elements.
    static constexpr bool supports_k(int64_t k) noexcept { return k > 0 && k % 256 == 0; }
    PrefillDenseMmq();
    ~PrefillDenseMmq();
    PrefillDenseMmq(const PrefillDenseMmq&) = delete;
    PrefillDenseMmq& operator=(const PrefillDenseMmq&) = delete;
    void run(int type, const void* weight, const float* input, float* output,
             int64_t k, int64_t m, int n, void* stream);
private:
    void* ctx_ = nullptr;
    void* quant_ = nullptr;
    size_t capacity_ = 0;
};

struct PrefillDenseMmqEnv {
    const char* value = nullptr;
    const char* name = nullptr;
};

// Dense MMQ env lookup with SEIDAN_ > SPARSION_ > STRATA_GLM_ precedence, returning the matched key name.
inline PrefillDenseMmqEnv lookup_prefill_dense_mmq_env() noexcept {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    static constexpr const char* kKeys[] = {
        "SEIDAN_PREFILL_DENSE_MMQ",
        "SPARSION_PREFILL_DENSE_MMQ",
        "STRATA_GLM_PREFILL_DENSE_MMQ",
    };
    for (const char* k : kKeys) {
        if (const char* v = std::getenv(k)) {
            return {v, k};
        }
    }
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    return {};
}

// Pure host resolver shared by Dense MMQ and Expert MMQ across Engine::open and Engine::set_switch.
inline PrefillMmqResolution resolve_prefill_mmq(const PrefillMmqResolveInput& in) {
    PrefillMmqResolution r;
    if (in.explicit_request.has_value()) {
        r.requested = *in.explicit_request;
        r.source = in.from_switch ? PrefillMmqSource::Switch : PrefillMmqSource::Explicit;
    } else if (in.env_value != nullptr) {
        r.requested = std::atoi(in.env_value) != 0;
        r.source = PrefillMmqSource::Env;
        if (in.env_name != nullptr) r.env_name = in.env_name;
    } else {
        r.requested = in.default_on;
        r.source = PrefillMmqSource::Default;
    }

    if (!r.requested) {
        r.effective = false;
        r.reason = "requested_off";
    } else if (!PrefillDenseMmq::supports_cc(in.cc_major, in.cc_minor)) {
        r.effective = false;
        r.reason = "requires_sm_120";
    } else if (!in.extra_requirement_ok) {
        r.effective = false;
        r.reason = in.extra_requirement_reason ? in.extra_requirement_reason : "image_unavailable";
    } else {
        r.effective = true;
        r.reason = "enabled";
    }
    r.validate_effective = in.validate_requested && r.effective;
    return r;
}

}
