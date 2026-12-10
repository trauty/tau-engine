#pragma once

#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/entity.h"
#include "tau/math.h"

#include <optional>

namespace tau::camera_system
{
    // the camera the main view shows: one with a transform and the highest camera_t::priority; a tie warns once and
    // takes the lowest guid; none: an invalid ref
    TAU_ENGINE_API entity_ref_t active(world_t& world);

    struct camera_matrices_t
    {
        mat4 view;
        mat4 projection;
        // projection x view
        mat4 view_proj;
    };

    // from the active camera through a point of the game view (input::mouse_position's units), with the matrices of
    // the frame on screen (what the player pointed at); no active camera: none
    TAU_ENGINE_API std::optional<ray_t> screen_ray(world_t& world, vec2 position);
    // where a world point shows in the game view, also outside it; behind the camera or no active camera: none
    TAU_ENGINE_API std::optional<vec2> world_to_screen(world_t& world, vec3 point);

    // the same for any camera's matrices and a view of that size (the editor's camera)
    TAU_ENGINE_API ray_t screen_ray(const camera_matrices_t& m, vec2 position, vec2 size);
    TAU_ENGINE_API std::optional<vec2> world_to_screen(const camera_matrices_t& m, vec3 point, vec2 size);

    // every camera's matrices for the output's aspect, after the transforms
    void update(ecs::registry_t& reg);

    // reverse-Z, no far plane, clip y flipped (Vulkan); vertical fov in degrees
    TAU_ENGINE_API mat4 projection(f32 fov_deg, f32 aspect, f32 near_plane);
    // right-handed, looking along forward
    TAU_ENGINE_API camera_matrices_t matrices(vec3 eye, vec3 forward, vec3 up, f32 fov_deg, f32 aspect, f32 near_plane);
} // namespace tau::camera_system
