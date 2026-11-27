#pragma once
// Bounded, admission-only conversion of the engine's nested cache/arena tables.
// Constructed only inside PublicGuard's active admission builder. No CUDA.
#include "strata/glm/expert_transfer_hooks.hpp"
#include <optional>
namespace strata::glm::telemetry {
struct EngineAdmissionTables {
    std::array<LayerInput, max_layers> layer{};
    std::array<uint32_t, max_layers * max_experts> order{};
    std::array<uint32_t, max_layers> pin{};
    std::array<int32_t, max_layers * max_experts> mapping{};
    std::array<int32_t, max_slots> inverse{};
};
// Recorder itself is already counted by hook_associated_bytes; optional's
// discriminator, nullable pointer and conservative option padding are extra.
constexpr uint64_t engine_fixed_extra_bytes = sizeof(std::optional<Recorder>) - sizeof(Recorder)
    + sizeof(Recorder*) + 32;
constexpr uint64_t engine_admission_total_bytes = sizeof(Storage) + hook_associated_bytes
    + sizeof(EngineAdmissionTables) + engine_fixed_extra_bytes;
static_assert(engine_admission_total_bytes <= budget_bytes, "engine admission exceeds 64 MiB; stop and report");
}
