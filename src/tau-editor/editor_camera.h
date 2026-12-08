#pragma once

#include "tau/math.h"

namespace tau { struct editor_context_t; }

namespace tau::editor
{
    struct editor_camera_t
    {
        vec3 position = {0.0f, 0.0f, 5.0f};
        quat rotation;
        f32 yaw = 0.0f;
        f32 pitch = 0.0f;
        f32 fov_deg = 45.0f;
        f32 near_plane = 0.1f;
    };

    // flies while the right button, pressed over the viewport, is held
    namespace editor_camera
    {
        void init(editor_context_t& ctx);
        // in Edit, after the panels
        void update(editor_context_t& ctx);
        bool flying();
    } // namespace editor_camera
} // namespace tau::editor
