#include "tau/components/camera.h"

#include "tau/assets/material.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"
#include "tau/serialization.h"

namespace tau::reflection
{
    void reflect_camera(ctx_t& ctx)
    {
        component<active_camera_tag>(ctx, "Active Camera Tag");

        component<camera_t>(ctx, "Camera")
            .field<&camera_t::fov_deg>("FOV")
            .field<&camera_t::near_plane>("Near Plane")
            .field<&camera_t::profile>("Profile")
            .field<&camera_t::effects>("Effects");

        // runtime now (the aspect follows the output, the projection has no far plane): dropped from old scenes
        static constexpr serialization::field_move_t GONE[] = {{"aspect"}, {"far_plane"}};
        serialization::register_field_moves<camera_t>(GONE);
    }
} // namespace tau::reflection
