#include "editor_camera.h"

#include "imgui.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/settings.h"
#include "tau/input.h"
#include "tau/time.h"

#include <algorithm>
#include <cmath>

namespace tau::editor::editor_camera
{
    namespace
    {
        constexpr f32 SPEED_STEP = 1.25f;
        constexpr f32 MIN_SPEED = 0.1f;
        constexpr f32 MAX_SPEED = 1000.0f;
        constexpr f32 MOUSE_SENSITIVITY = 0.0015f;

        bool g_flying = false;
        bool g_speed_changed = false;

        // the mouse goes to the camera, not the UI
        void set_flying(bool flying)
        {
            g_flying = flying;
            input::set_mouse_relative_mode(flying);
            ImGuiIO& io = ImGui::GetIO();
            if (flying) { io.ConfigFlags |= ImGuiConfigFlags_NoMouse; }
            else
            {
                io.ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
            }
        }

        void land(editor_context_t& ctx)
        {
            if (!g_flying) { return; }

            set_flying(false);
            if (g_speed_changed)
            {
                g_speed_changed = false;
                settings::save(ctx);
            }
        }
    } // namespace

    void init(editor_context_t&)
    {
        events::on(events::event_e::PLAY_STARTING, [](world_t&, editor_context_t& ctx) { land(ctx); });
    }

    bool flying() { return g_flying; }

    void update(editor_context_t& ctx)
    {
        using input::mouse_button_e;

        const bool held = input::get_mouse_button(mouse_button_e::Right);
        if (!g_flying && held && ctx.is_viewport_hovered && input::get_mouse_button_down(mouse_button_e::Right))
        {
            set_flying(true);
        }
        if (!held) { land(ctx); }
        if (!g_flying) { return; }

        const f32 scroll = input::get_scroll_delta();
        if (scroll != 0.0f)
        {
            ctx.fly_speed = std::clamp(ctx.fly_speed * std::pow(SPEED_STEP, scroll), MIN_SPEED, MAX_SPEED);
            g_speed_changed = true;
        }

        editor_camera_t& cam = ctx.editor_camera;
        const vec3 forward = tau::forward(cam.rotation);
        const vec3 right = tau::right(cam.rotation);

        f32 step = ctx.fly_speed * time::get_dt();
        if (input::get_key(input::key_e::LeftShift)) { step *= 2.0f; }

        if (input::get_key(input::key_e::W)) { cam.position += forward * step; }
        if (input::get_key(input::key_e::S)) { cam.position -= forward * step; }
        if (input::get_key(input::key_e::D)) { cam.position += right * step; }
        if (input::get_key(input::key_e::A)) { cam.position -= right * step; }

        const vec2 mouse_delta = input::get_mouse_delta();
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
} // namespace tau::editor::editor_camera
