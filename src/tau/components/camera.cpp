#include "tau/components/camera.h"

#include "tau/assets/material.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

namespace tau::reflection
{
    void reflect_camera(types_t& types)
    {
        // runtime now (the aspect follows the output, the projection has no far plane): dropped from old scenes
        static constexpr field_move_t GONE[] = {{"aspect"}, {"far_plane"}};

        component<camera_t>(types, icon("camera"),
                            tooltip("Looks down its -Z, +Y up; the projection is reverse-Z with no far plane"))
            .field<&camera_t::fov_deg>(label("FOV"), range(1.0, 179.0), units::DEGREES, tooltip("Vertical"))
            .field<&camera_t::near_plane>(min(0.001), step(0.001), units::METRES)
            .field<&camera_t::priority>(tooltip("The main view shows the camera with the highest priority"))
            .field<&camera_t::profile>()
            .field<&camera_t::effects>(tooltip("Single pass post effect materials, in order"))
            .moved_fields(GONE);
    }
} // namespace tau::reflection
