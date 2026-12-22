#include "editor_camera.h"

#include "tau-editor/events.h"
#include "tau-editor/settings.h"
#include "tau/asset.h"
#include "tau/assets/mesh.h"
#include "tau/components/renderer.h"
#include "tau/components/transform.h"
#include "tau/ecs.h"
#include "tau/input.h"
#include "tau/systems/transform.h"
#include "tau/time.h"
#include "tau/window.h"
#include "tau/world.h"

#include <SDL3/SDL_events.h>
#include <algorithm>
#include <cmath>
#include <utility>

namespace tau::editor::editor_camera
{
    namespace
    {
        constexpr f32 SPEED_STEP = 1.25f;
        constexpr f32 MIN_SPEED = 0.1f;
        constexpr f32 MAX_SPEED = 1000.0f;
        constexpr f32 MOUSE_SENSITIVITY = 0.0015f;

        f32 g_fly_speed = 10.0f;
        bool g_flying = false;
        bool g_speed_changed = false;

        enum held_e : u32
        {
            FORWARD = 1u << 0u,
            BACK = 1u << 1u,
            LEFT = 1u << 2u,
            RIGHT = 1u << 3u,
            FAST = 1u << 4u,
            LOOK = 1u << 5u,
        };

        constexpr std::pair<SDL_Scancode, held_e> KEYS[] = {
            {SDL_SCANCODE_W,      FORWARD},
            {SDL_SCANCODE_S,      BACK   },
            {SDL_SCANCODE_A,      LEFT   },
            {SDL_SCANCODE_D,      RIGHT  },
            {SDL_SCANCODE_LSHIFT, FAST   },
        };

        u32 g_held = 0;
        // since the last update
        bool g_look_pressed = false;
        vec2 g_motion;
        f32 g_scroll = 0.0f;

        void hold(held_e what, bool down) { g_held = down ? g_held | what : g_held & ~static_cast<u32>(what); }

        // the mouse goes to the camera, not the UI (scene_view keeps ImGui off a held pointer)
        void set_flying(bool flying)
        {
            g_flying = flying;
            input::detail::set_host_capture(flying);
        }

        void land()
        {
            if (!g_flying) { return; }

            set_flying(false);
            if (g_speed_changed)
            {
                g_speed_changed = false;
                settings::save();
            }
        }
    } // namespace

    void init()
    {
        events::on(events::event_e::PLAY_STARTING, [](world_t&, editor_context_t&) { land(); });
    }

    bool flying() { return g_flying; }

    f32 fly_speed() { return g_fly_speed; }

    void set_fly_speed(f32 speed) { g_fly_speed = std::clamp(speed, MIN_SPEED, MAX_SPEED); }

    void process(const SDL_Event& event)
    {
        switch (event.type)
        {
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
            for (const auto& [key, what] : KEYS)
            {
                if (event.key.scancode == key) { hold(what, event.key.down); }
            }
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (event.button.button != SDL_BUTTON_RIGHT) { break; }
            hold(LOOK, event.button.down);
            g_look_pressed |= event.button.down;
            break;
        case SDL_EVENT_MOUSE_MOTION: g_motion += vec2{event.motion.xrel, event.motion.yrel}; break;
        case SDL_EVENT_MOUSE_WHEEL: g_scroll += event.wheel.y; break;
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            if (SDL_GetWindowFromEvent(&event) == window::handle()) { g_held = 0; }
            break;
        }
    }

    void update(editor_camera_t& cam, bool view_hovered)
    {
        const bool pressed = std::exchange(g_look_pressed, false);
        const vec2 mouse_delta = std::exchange(g_motion, {});
        const f32 scroll = std::exchange(g_scroll, 0.0f);

        const bool held = (g_held & LOOK) != 0;
        if (!g_flying && held && view_hovered && pressed) { set_flying(true); }
        if (!held) { land(); }
        if (!g_flying) { return; }

        if (scroll != 0.0f)
        {
            set_fly_speed(g_fly_speed * std::pow(SPEED_STEP, scroll));
            g_speed_changed = true;
        }

        const vec3 forward = tau::forward(cam.rotation);
        const vec3 right = tau::right(cam.rotation);

        f32 step = g_fly_speed * time::get_dt();
        if (g_held & FAST) { step *= 2.0f; }

        if (g_held & FORWARD) { cam.position += forward * step; }
        if (g_held & BACK) { cam.position -= forward * step; }
        if (g_held & RIGHT) { cam.position += right * step; }
        if (g_held & LEFT) { cam.position -= right * step; }

        if (mouse_delta.x != 0.0f || mouse_delta.y != 0.0f)
        {
            cam.yaw -= mouse_delta.x * MOUSE_SENSITIVITY;
            const f32 pitch_limit = radians(90.0f);
            cam.pitch = std::clamp(cam.pitch - mouse_delta.y * MOUSE_SENSITIVITY, -pitch_limit, pitch_limit);

            const quat q_yaw = angle_axis(cam.yaw, vec3{0.0f, 1.0f, 0.0f});
            const quat q_pitch = angle_axis(cam.pitch, vec3{1.0f, 0.0f, 0.0f});
            cam.rotation = q_yaw * q_pitch;
        }
    }

    void frame(world_t& world, editor_camera_t& cam, std::span<const ecs::entity_t> entities)
    {
        bool any = false;
        vec3 center = {0.0f, 0.0f, 0.0f};
        f32 radius = 0.0f;
        auto merge = [&](vec3 c, f32 r)
        {
            const vec3 offset = c - center;
            const f32 distance = length(offset);
            if (!any || distance + radius <= r)
            {
                center = c;
                radius = r;
                any = true;
            }
            else if (distance + r > radius)
            {
                const f32 merged = (distance + radius + r) * 0.5f;
                center = center + offset * ((merged - radius) / distance);
                radius = merged;
            }
        };

        for (const ecs::entity_t entity : entities)
        {
            if (!world.registry.valid(entity) || !world.registry.all_of<transform_t, mesh_renderer_t>(entity))
            {
                continue;
            }

            const mesh_t* mesh = assets::get(world.registry.get<mesh_renderer_t>(entity).mesh);
            if (!mesh) { continue; }

            const vec3 c =
                transform_point(transform_system::shown_world_matrix(world.registry, entity), mesh->local_center);
            const vec3 scale = transform_system::shown_world_scale(world.registry, entity);
            merge(c, std::max(mesh->local_radius * std::max({scale.x, scale.y, scale.z}), 0.01f));
        }

        for (const ecs::entity_t entity : entities)
        {
            if (any) { break; }
            if (world.registry.valid(entity) && world.registry.all_of<transform_t>(entity))
            {
                merge(transform_system::shown_world_position(world.registry, entity), 1.0f);
            }
        }
        if (!any) { return; }

        const f32 half_fov = radians(cam.fov_deg) * 0.5f;
        const f32 distance = radius / std::sin(half_fov) * 1.1f;
        cam.position = center - tau::forward(cam.rotation) * distance;
    }
} // namespace tau::editor::editor_camera
