// src/model/model_registry.cpp - the static model table (see include/seidan/model/model_registry.hpp).
#include "seidan/model/model_registry.hpp"

namespace seidan::model {
namespace {

// The two spellings src/glm/model.cpp accepts for a GLM-5.3-Flash pack.
constexpr const char* kGlm53Spellings[] = {"glm5next", "glm5-next"};

constexpr ModelRegistryEntry kRegistry[] = {
    {ModelFamily::glm53_flash, kGlm53Spellings[0], kGlm53Spellings,
     sizeof(kGlm53Spellings) / sizeof(kGlm53Spellings[0])},
};
constexpr size_t kRegistrySize = sizeof(kRegistry) / sizeof(kRegistry[0]);

} // namespace

const ModelRegistryEntry* find_model_by_arch(std::string_view arch) noexcept {
    if (arch.empty()) return nullptr;
    for (size_t i = 0; i < kRegistrySize; ++i) {
        const ModelRegistryEntry& e = kRegistry[i];
        for (size_t s = 0; s < e.arch_spelling_count; ++s)
            if (arch == std::string_view(e.arch_spellings[s])) return &e;
    }
    return nullptr;
}

size_t model_registry_size() noexcept { return kRegistrySize; }

const ModelRegistryEntry* model_registry_entry(size_t i) noexcept { return i < kRegistrySize ? &kRegistry[i] : nullptr; }

} // namespace seidan::model
