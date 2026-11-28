// include/seidan/model/model_registry.hpp - the static table of model architectures this build knows.
//
// One entry today (GLM-5.3-Flash).  The table is a constant array compiled into the library: no virtual functions,
// no std::function, no registration at start-up.  An entry names the computation family only; where a pack comes
// from, how it is quantized and what an API calls it belong to the launcher, not here.
//
// Lookup is an exact byte match on the pack's `architecture` string, the same rule as the loader
// (src/glm/model.cpp): no case folding, no whitespace trimming.  Both spellings the loader accepts resolve to the
// same entry.  Anything else - unknown, empty, different case, surrounding spaces - returns nullptr; nothing throws.
//
// C++17.
#pragma once

#include <cstddef>
#include <string_view>

namespace seidan::model {

enum class ModelFamily : int {
    glm53_flash = 1,   // MLA + DSA / KDA hybrid with hyper-connections and a 288-expert MoE (strata::glm::Glm53Arch)
};

struct ModelRegistryEntry {
    ModelFamily family;
    const char* canonical_arch;            // the spelling this table treats as primary
    const char* const* arch_spellings;     // every accepted `architecture` value, canonical first
    size_t arch_spelling_count;
};

/// The entry whose arch_spellings contain `arch` exactly, or nullptr.
const ModelRegistryEntry* find_model_by_arch(std::string_view arch) noexcept;

/// The whole table, for listing and tests.
size_t model_registry_size() noexcept;
const ModelRegistryEntry* model_registry_entry(size_t i) noexcept;   // nullptr when i is out of range

} // namespace seidan::model
