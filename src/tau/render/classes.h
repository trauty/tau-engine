#pragma once

#include "tau/asset.h"
#include "tau/assets/class_list_format.h"
#include "tau/defines.h"

#include <span>
#include <string>

// the cooked class list: ids of the material classes (the material rows') and of the particle classes, engine passes
// cooked against them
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

    // among its kind; TAU_MATERIAL_CLASS_NONE: not a class of the applied list; any thread
    TAU_ENGINE_API u32 index_of(asset_guid_t shader, class_kind_e kind = class_kind_e::MATERIAL);
    // a class of the applied or the prepared list
    TAU_ENGINE_API bool is_class(asset_guid_t shader);
    // prepared as changing and not applied yet: its materials draw as the placeholder
    bool changing(asset_guid_t shader);
    TAU_ENGINE_API u32 count(class_kind_e kind = class_kind_e::MATERIAL);
    TAU_ENGINE_API std::string name(u32 index, class_kind_e kind = class_kind_e::MATERIAL);
    // an IShadedClass: its pixels are lit by its own shade()
    TAU_ENGINE_API bool shaded(u32 index);
    // an IParticlePixel: its pixels come from its own pixel()
    bool particle_pixel(u32 index);
} // namespace tau::renderer::classes
