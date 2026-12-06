#pragma once

#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"

namespace tau::camera_system
{
    TAU_ENGINE_API void set_fov(ecs::registry_t& reg, ecs::entity_t entity, f32 fov_deg);
    TAU_ENGINE_API ecs::entity_t get_active_camera(ecs::registry_t& reg);

    TAU_ENGINE_API void update(ecs::registry_t& reg);

    struct camera_matrices_t
    {
        mat4 view;
        mat4 projection;
        // projection x view
        mat4 view_proj;
    };

    // reverse-Z, no far plane, clip y flipped (Vulkan); vertical fov in degrees
    TAU_ENGINE_API mat4 projection(f32 fov_deg, f32 aspect, f32 near_plane);
    // right-handed, looking along forward
    TAU_ENGINE_API camera_matrices_t matrices(vec3 eye, vec3 forward, vec3 up, f32 fov_deg, f32 aspect, f32 near_plane);
} // namespace tau::camera_system