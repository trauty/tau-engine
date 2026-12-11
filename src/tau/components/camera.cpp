#include "tau/components/camera.h"

#include "tau/assets/material.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"
#include "tau/serialization.h"

namespace tau::reflection
{
    void reflect_camera(ctx_t& ctx)
    {
        component<camera_t>(ctx)
            .tooltip("Looks down its -Z, +Y up; the projection is reverse-Z with no far plane")
            .field<&camera_t::fov_deg>("FOV")
            .range(1.0, 179.0)
            .unit(units::DEGREES)
            .tooltip("Vertical")
            .field<&camera_t::near_plane>()
            .min(0.001)
            .step(0.001)
            .unit(units::METRES)
            .field<&camera_t::priority>()
            .tooltip("The main view shows the camera with the highest priority")
            .field<&camera_t::profile>()
            .field<&camera_t::effects>()
            .tooltip("Single pass post effect materials, in order");

        // runtime now (the aspect follows the output, the projection has no far plane): dropped from old scenes
        static constexpr serialization::field_move_t GONE[] = {{"aspect"}, {"far_plane"}};
        serialization::register_field_moves<camera_t>(GONE);
    }
} // namespace tau::reflection
