#pragma once

#include "tau/asset.h"
#include "tau/defines.h"

#include <string>

// the cooked material class list: class ids for the material rows, engine passes cooked against the classes
namespace tau::renderer::classes
{
    // the project's list, else the engine's: the overridden passes mounted over the engine's, every row re-resolved
    // after the cooked trees are mounted, before pipelines::build_all()
    TAU_ENGINE_API void load();
    void shutdown();

    // TAU_MATERIAL_CLASS_NONE: not a class of the list; any thread
    TAU_ENGINE_API u32_t index_of(asset_guid_t shader);
    TAU_ENGINE_API u32_t count();
    TAU_ENGINE_API std::string name(u32_t index);
    // an IShadedClass: its pixels are lit by its own shade()
    TAU_ENGINE_API bool shaded(u32_t index);
} // namespace tau::renderer::classes
