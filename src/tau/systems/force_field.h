#pragma once

#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"
#include "tau/rhi/gpu_structs.h"

#include <span>

namespace tau { struct force_field_t; }

// the world's force fields as the shaders read them (tau_force_field.slang)
namespace tau::force_field_system
{
    // after the transforms; dt: seconds since the last one, for what a field's own motion carries along
    void update(ecs::registry_t& reg, f32 dt);
    // until the next update
    TAU_ENGINE_API std::span<const gpu::ForceField> fields(const ecs::registry_t& reg);
    // entity::teleport: those at it or below it jumped, no air goes along
    void teleport(ecs::registry_t& reg, ecs::entity_t entity);

    // one that stands still with this world matrix; false: its shape has no volume
    TAU_ENGINE_API bool describe(const force_field_t& field, const mat4& world, gpu::ForceField& out);
    // some of them has air in motion there
    TAU_ENGINE_API bool stirs(std::span<const gpu::ForceField> fields, vec3 at);
    // some solid one may touch the sphere
    TAU_ENGINE_API bool presses(std::span<const gpu::ForceField> fields, vec3 at, f32 radius);
    // metres per second at a world point, as the shaders have it; share: how much air there is, 0 outside of all
    TAU_ENGINE_API vec3 air_velocity(std::span<const gpu::ForceField> fields, vec3 at, f32& share);
} // namespace tau::force_field_system
