#pragma once

#include "strata/glm/model.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace strata::glm {

// Raw GGUF expert blob: gate rows, up rows, down rows. No repacking/dequantization.
struct CpuExpertFormat {
    int gate_up_type = -1, down_type = -1;
    int n_embd = 4096, n_ff = 2048;
    float clamp = 10.f;
    size_t gate_up_row = 0, down_row = 0, up_offset = 0, down_offset = 0, blob_bytes = 0;
    static CpuExpertFormat from_layer(const Model& model, int il);
    static CpuExpertFormat make(int gate_up_type, int down_type, float clamp = 10.f);
};

struct CpuExpertEntry {
    const uint8_t* blob = nullptr; // caller-owned RAM, must remain live until compute returns
    int token = 0;
    int output_slot = 0;
};

enum class CpuExpertBackend { automatic, ggml, avx512 };
struct CpuExpertTiming { double input_ms = 0, gate_up_ms = 0, quant_ms = 0, down_ms = 0; };

// One persistent pool may serve all layers. Single calling thread; compute is synchronous.
// N worker threads (caller waits), physical cores first, then SMT siblings when pin=true.
// Scratch and job descriptions are allocated only in the constructor; no allocation per call.
class CpuExperts {
public:
    static constexpr int max_tokens = 4, max_entries = 32;
    explicit CpuExperts(int threads = 8, CpuExpertBackend backend = CpuExpertBackend::automatic, bool pin = true);
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;
    // x: F32 [tokens][4096], out: F32 [output_slots][4096], unique output_slot per entry.
    // Entries sharing a blob are grouped (up to four) to decode its weights once per row.
    // Output is unweighted. Zero entries are allowed; tokens must still be in 1..4.
    void compute(const CpuExpertFormat& format, const CpuExpertEntry* entries, size_t count,
                 const float* x, int tokens, float* out, size_t output_slots, CpuExpertTiming* timing = nullptr);
    bool uses_avx512() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::glm
