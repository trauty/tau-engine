#include "camera.h"

#include "tau/components/camera.h"
#include "tau/components/transform.h"
#include "tau/input.h"
#include "tau/log.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/context.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>

namespace tau::camera_system
{
    namespace
    {
        // the tie active() last warned about, 0: none
        struct active_state_t
        { u64_t warned_tie = 0; };

        // the tie-break: the guid, entities without one after every guid
        u64_t order_key(const ecs::registry_t& reg, ecs::entity_t entity)
        {
            const u64_t guid = guid_system::of(reg, entity);
            return guid != 0 ? guid : (1ull << 63) | static_cast<u64_t>(ecs::get_entity_id(entity));
        }

        u64_t mix(u64_t v)
        {
            v ^= v >> 33;
            v *= 0xff51afd7ed558ccdull;
            v ^= v >> 33;
            return v;
        }
    } // namespace

    entity_ref_t active(world_t& world)
    {
        ecs::registry_t& reg = world.registry;
        ecs::entity_t best = ecs::NULL_ENTITY;
        i32 best_priority = 0;
        u64_t best_key = 0;
        u32_t tied = 0;
        // order-free: the same tie warns once
        u64_t tie = 0;
        for (auto [entity, camera, transform] : reg.view<camera_t, transform_t>().each())
        {
            const u64_t key = order_key(reg, entity);
            if (best == ecs::NULL_ENTITY || camera.priority > best_priority)
            {
                best = entity;
                best_priority = camera.priority;
                best_key = key;
                tied = 0;
                tie = mix(key);
            }
            else if (camera.priority == best_priority)
            {
                tied++;
                tie ^= mix(key);
                if (key < best_key)
                {
                    best = entity;
                    best_key = key;
                }
            }
        }

        active_state_t& state = reg.ctx().emplace<active_state_t>();
        if (tied == 0) { state.warned_tie = 0; }
        else if (state.warned_tie != tie)
        {
            state.warned_tie = tie;
            const entity_ref_t shown{&world, best};
            TAU_LOG_WARN("CAMERA", "{} cameras share the highest priority {}: '{}' shows (the lowest guid)", tied + 1,
                         best_priority, shown.name());
        }
        return {&world, best};
    }

    std::optional<ray_t> screen_ray(world_t& world, vec2 position)
    {
        const entity_ref_t camera = active(world);
        if (!camera) { return std::nullopt; }
        const camera_t& c = camera.get<camera_t>();
        return screen_ray({c.view, c.projection, c.view_proj}, position, input::view_size());
    }

    std::optional<vec2> world_to_screen(world_t& world, vec3 point)
    {
        const entity_ref_t camera = active(world);
        if (!camera) { return std::nullopt; }
        const camera_t& c = camera.get<camera_t>();
        return world_to_screen({c.view, c.projection, c.view_proj}, point, input::view_size());
    }

    ray_t screen_ray(const camera_matrices_t& m, vec2 position, vec2 size)
    {
        const f32 ndc_x = position.x / std::max(size.x, 1.0f) * 2.0f - 1.0f;
        const f32 ndc_y = position.y / std::max(size.y, 1.0f) * 2.0f - 1.0f;

        // in view space, where the eye is the origin: precise far from the world's origin; reverse z: near is depth 1
        const vec4 on_near = inverse(m.projection) * vec4{ndc_x, ndc_y, 1.0f, 1.0f};
        const mat4 to_world = inverse(m.view);
        const vec4 direction = to_world * vec4{on_near.xyz() / on_near.w, 0.0f};
        return {translation_of(to_world), normalize(direction.xyz())};
    }

    std::optional<vec2> world_to_screen(const camera_matrices_t& m, vec3 point, vec2 size)
    {
        const vec4 clip = m.view_proj * vec4{point, 1.0f};
        if (clip.w <= 1e-5f) { return std::nullopt; }
        return vec2{(clip.x / clip.w * 0.5f + 0.5f) * size.x, (clip.y / clip.w * 0.5f + 0.5f) * size.y};
    }

    void update(ecs::registry_t& reg)
    {
        const VkExtent2D extent = tau::renderer::frame::logical_extent();
        if (extent.width == 0 || extent.height == 0) { return; }
        const f32 aspect = static_cast<f32>(extent.width) / static_cast<f32>(extent.height);

        auto view = reg.view<camera_t, transform_t>();
        for (const ecs::entity_t entity : view)
        {
            camera_t& cam = view.get<camera_t>(entity);
            const mat4 world = transform_system::shown_world_matrix(reg, entity);
            cam.aspect = aspect;
            // looks down its -Z
            const camera_matrices_t m =
                matrices(translation_of(world), -world[2].xyz(), world[1].xyz(), cam.fov_deg, aspect, cam.near_plane);
            cam.view = m.view;
            cam.projection = m.projection;
            cam.view_proj = m.view_proj;
        }
    }

    mat4 projection(f32 fov_deg, f32 aspect, f32 near_plane)
    {
        mat4 p = perspective_reverse_infinite_rh_zo(radians(fov_deg), aspect, near_plane);
        flip_clip_y(p);
        return p;
    }

    camera_matrices_t matrices(vec3 eye, vec3 forward, vec3 up, f32 fov_deg, f32 aspect, f32 near_plane)
    {
        camera_matrices_t m;
        m.projection = projection(fov_deg, aspect, near_plane);
        m.view = look_at_rh(eye, eye + forward, up);
        m.view_proj = m.projection * m.view;
        return m;
    }
} // namespace tau::camera_system
