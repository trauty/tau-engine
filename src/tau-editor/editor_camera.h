#pragma once

#include "tau/ecs_fwd.h"
#include "tau/math.h"

#include <span>

union SDL_Event;

namespace tau { struct world_t; }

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

    // flies a camera while the right button, pressed over its view, is held
    namespace editor_camera
    {
        void init();
        // its own keys and mouse: in Play the input is the game's
        void process(const SDL_Event& event);
        // after the panels
        void update(editor_camera_t& camera, bool view_hovered);
        bool flying();

        // m/s, the scroll wheel scales it while flying; saved with the editor settings
        f32 fly_speed();
        void set_fly_speed(f32 speed);

        // the entities' bounds in view, or their positions without a mesh
        void frame(world_t& world, editor_camera_t& camera, std::span<const ecs::entity_t> entities);
    } // namespace editor_camera
} // namespace tau::editor
