#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include <span>
#include <string>

// the cooked material class list: class ids for the material rows, engine passes cooked against the classes
namespace tau::renderer::classes
{
    // prepare() then apply(): after the cooked trees are mounted, before the pipelines' build
    TAU_ENGINE_API void load();
    // the project's list, else the engine's, read now: the overridden passes mounted over the engine's (their kernels
    // rebuild against it, pipelines::refresh); the ids stay the applied list's until apply(), the materials of the
    // classes in `changing` and of classes the applied list lacks draw as the placeholder meanwhile
    TAU_ENGINE_API void prepare(std::span<const asset_guid_t> changing = {});
    // the prepared list's ids and names, every row re-resolved
    TAU_ENGINE_API void apply();
    void shutdown();

    // TAU_MATERIAL_CLASS_NONE: not a class of the applied list; any thread
    TAU_ENGINE_API u32 index_of(asset_guid_t shader);
    // a class of the applied or the prepared list
    TAU_ENGINE_API bool is_class(asset_guid_t shader);
    // prepared as changing and not applied yet: its materials draw as the placeholder
    bool changing(asset_guid_t shader);
    TAU_ENGINE_API u32 count();
    TAU_ENGINE_API std::string name(u32 index);
    // an IShadedClass: its pixels are lit by its own shade()
    TAU_ENGINE_API bool shaded(u32 index);
} // namespace tau::renderer::classes
