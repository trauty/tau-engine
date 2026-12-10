#include "camera.h"

#include "tau/components/camera.h"
#include "tau/components/transform.h"
#include "tau/math.h"
#include "tau/render/frame.h"
#include "tau/rhi/context.h"
#include "tau/systems/transform.h"

namespace tau::camera_system
{
    void set_fov(ecs::registry_t& reg, ecs::entity_t entity, f32 fov_deg)
    {
        if (camera_t* cam = reg.try_get<camera_t>(entity)) { cam->fov_deg = fov_deg; }
    }

    ecs::entity_t get_active_camera(ecs::registry_t& reg)
    {
        auto view = reg.view<active_camera_tag>();
        return view.empty() ? ecs::NULL_ENTITY : view.front();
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
