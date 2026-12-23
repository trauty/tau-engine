#include "effect_preview.h"

#include "tau-editor/events.h"
#include "tau-editor/particle_edit.h"
#include "tau-editor/preview.h"
#include "tau-editor/settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/assets/mesh.h"
#include "tau/components/force_field.h"
#include "tau/components/particles.h"
#include "tau/components/renderer.h"
#include "tau/entity.h"
#include "tau/particles/particles.h"
#include "tau/particles/particles_internal.h"
#include "tau/render/frame.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/time.h"
#include "tau/world.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <string>
#include <unordered_map>
#include <utility>

namespace tau::editor::effect_preview
{
    namespace
    {
        namespace frame = renderer::frame;

        constexpr std::string_view FLOOR_MESH = "engine://assets/models/preview_floor.glb/floor.mesh";
        constexpr u32 OUTPUT = "EffectPreviewOutput"_h;
        constexpr u32 VIEW = "EffectPreview"_h;

        // a dark sky: what glows and what is lit both stand out
        constexpr f32 SKY_NITS_PER_LUX = 0.012f;
        constexpr vec2 LEAST = {200.0f, 150.0f};
        // of the canvas, each way
        constexpr f32 MOST = 0.5f;
        // metres and seconds: the sphere the camera starts with, how high the source goes, the circle it moves on
        constexpr f32 VIEW_RADIUS = 1.5f;
        constexpr f32 VIEW_HEIGHT = 1.0f;
        constexpr f32 RAISED = 1.0f;
        constexpr f32 CIRCLE = 1.0f;
        constexpr f64 ROUND = 3.0;
        // metres per second
        constexpr f32 WIND = 3.0f;

        struct light_info_t
        {
            const char* id;
            const char* icon;
            const char* tooltip;
            f32 lux;
        };
        constexpr std::array<light_info_t, static_cast<size_t>(light_e::COUNT)> LIGHTS = {
            {
             {"indoors", "light", "Light: indoors, 500 lux", 500.0f},
             {"daylight", "light.directional", "Light: daylight, 100,000 lux", 100000.0f},
             {"night", "light.night", "Light: night, 1 lux", 1.0f},
             }
        };
        const light_info_t& info_of(light_e light) { return LIGHTS[static_cast<size_t>(light)]; }

        // how an effect is looked at, kept while the project is open
        struct look_t
        {
            preview::orbit_t orbit = {radians(30.0f), radians(-14.0f), 1.0f};
            vec3 at = {0.0f, VIEW_HEIGHT, 0.0f};
            bool raised = false;
        };

        struct state_t
        {
            options_t options;
            asset_t<mesh_t> floor;
            std::unique_ptr<world_t> world;
            entity_ref_t source;
            entity_ref_t wind;
            light_e lit = light_e::COUNT;
            std::unordered_map<asset_guid_t, look_t> looks;
            bool paused = false;
            bool moving = false;
            f64 moved = 0.0;
            bool windy = false;

            asset_handle_t effect;
            // drawn this frame, its image's size in pixels
            bool shown = false;
            u32 width = 0;
            u32 height = 0;
            // of the canvas, with its margin
            vec2 covered;
        };
        state_t g;

        void restart()
        {
            if (g.world) { particles::detail::clear(*g.world); }
            g.moved = 0.0;
        }

        void drop_world()
        {
            g.world.reset();
            g.source = {};
            g.wind = {};
            g.lit = light_e::COUNT;
        }

        preview::rig_t rig() { return {info_of(g.options.light).lux, SKY_NITS_PER_LUX}; }

        void make_world()
        {
            g.world = preview::make_world(rig());
            g.lit = g.options.light;
            entity::create(*g.world, "Floor").add<mesh_renderer_t>().mesh = g.floor;
            g.source = entity::create(*g.world, "Effect");
            g.source.add<particle_source_t>();
            g.wind = entity::create(*g.world, "Wind");
            g.wind.add<force_field_t>() = {
                .shape = force_shape_e::EVERYWHERE, .wind = {WIND, 0.0f, 0.0f}
            };
        }

        frame::view_desc_t view_of(const look_t& look)
        {
            const f32 aspect = static_cast<f32>(g.width) / static_cast<f32>(std::max(g.height, 1u));
            frame::view_desc_t v = preview::view(*g.world, look.at, VIEW_RADIUS, look.orbit, aspect, "Effect preview");
            v.z_near = 0.05f;
            return v;
        }

        // the point under the mouse stays there
        void pan(look_t& look)
        {
            const frame::view_desc_t v = view_of(look);
            const ImVec2 by = ImGui::GetIO().MouseDelta;
            const f32 metres = 2.0f * length(v.position - look.at) * std::tan(radians(v.fov_deg) * 0.5f) /
                               static_cast<f32>(std::max(g.height, 1u));
            const vec3 right = normalize(cross(v.forward, v.up));
            look.at = look.at - right * (by.x * metres) + v.up * (by.y * metres);
        }

        // what lies over the image is read on a bright effect too
        void draw_backing(ImVec2 min, ImVec2 max)
        {
            ImGui::GetWindowDrawList()->AddRectFilled(min, max, theme::color(theme::color_e::CANVAS, 0.6f),
                                                      theme::radius(theme::radius_e::SMALL));
        }

        constexpr u32 BUTTONS = 6;
        void draw_buttons(look_t& look)
        {
            using widgets::button_e;
            const ImVec2 at = ImGui::GetCursorScreenPos();
            const f32 side = ImGui::GetFrameHeight();
            draw_backing(at, {at.x + static_cast<f32>(BUTTONS) * side, at.y + side});
            const auto toggled = [](bool on) { return on ? button_e::TOGGLED : button_e::NORMAL; };
            if (widgets::icon_button("##restart", "loop", "Restart")) { restart(); }
            ImGui::SameLine(0.0f, 0.0f);
            if (widgets::icon_button("##pause", g.paused ? "play" : "pause", g.paused ? "Resume" : "Pause",
                                     toggled(g.paused), g.paused))
            {
                g.paused = !g.paused;
            }
            ImGui::SameLine(0.0f, 0.0f);
            if (widgets::icon_button("##move", "preview.move", "Move the source in a circle", toggled(g.moving),
                                     g.moving))
            {
                g.moving = !g.moving;
                restart();
            }
            ImGui::SameLine(0.0f, 0.0f);
            if (widgets::icon_button("##raise", "preview.raise", "The source 1 m above the floor", toggled(look.raised),
                                     look.raised))
            {
                look.raised = !look.raised;
                restart();
            }
            ImGui::SameLine(0.0f, 0.0f);
            if (widgets::icon_button("##wind", "force_field", "Wind of 3 m/s, for steps that read the force fields",
                                     toggled(g.windy), g.windy))
            {
                g.windy = !g.windy;
            }
            ImGui::SameLine(0.0f, 0.0f);
            const light_info_t& light = info_of(g.options.light);
            if (widgets::icon_button("##light", light.icon, light.tooltip))
            {
                g.options.light =
                    static_cast<light_e>((static_cast<u32>(g.options.light) + 1) % static_cast<u32>(light_e::COUNT));
                settings::save();
            }
        }

        // the left top corner, the other one stays where it is; shown: its size now
        void draw_grip(ImVec2 min, ImVec2 shown, f32 scale)
        {
            const f32 side = ImGui::GetFrameHeight() * 0.6f;
            ImGui::SetCursorScreenPos(min);
            ImGui::InvisibleButton("##size", {side, side});
            const bool lit = ImGui::IsItemHovered() || ImGui::IsItemActive();
            if (lit) { ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNWSE); }
            if (ImGui::IsItemActive())
            {
                const ImVec2 by = ImGui::GetIO().MouseDelta;
                if (by.x != 0.0f) { g.options.size.x = std::max((shown.x - by.x) / scale, LEAST.x); }
                if (by.y != 0.0f) { g.options.size.y = std::max((shown.y - by.y) / scale, LEAST.y); }
            }
            if (ImGui::IsItemDeactivated()) { settings::save(); }
            const f32 pad = theme::space(theme::space_e::XS);
            ImGui::GetWindowDrawList()->AddTriangleFilled(
                {min.x + pad, min.y + pad}, {min.x + side, min.y + pad}, {min.x + pad, min.y + side},
                theme::color(lit ? theme::color_e::TEXT : theme::color_e::TEXT_MUTED));
        }
    } // namespace

    const options_t& options() { return g.options; }

    void set_options(const options_t& options)
    {
        g.options = options;
        g.options.size = {std::max(options.size.x, LEAST.x), std::max(options.size.y, LEAST.y)};
    }

    std::string_view light_id(light_e light) { return info_of(light).id; }

    void init()
    {
        g.floor = assets::pin(assets::load_async<mesh_t>(FLOOR_MESH));
        // the game library's types leave the world first
        events::on(events::event_e::TYPES_UNLOADING, [](world_t&, editor_context_t&) { drop_world(); });
        events::on(events::event_e::PROJECT_OPENED,
                   [](world_t&, editor_context_t&)
                   {
                       drop_world();
                       g.looks.clear();
                   });
    }

    void shutdown()
    {
        drop_world();
        assets::unpin(g.floor.handle);
        g.floor = {};
    }

    vec2 covered() { return g.options.shown ? g.covered : vec2{}; }

    void draw(asset_handle_t effect, ImVec2 canvas_min, ImVec2 canvas_max)
    {
        if (!g.options.shown) { return; }
        const f32 scale = ImGui::GetStyle().FontScaleMain;
        const f32 margin = theme::space(theme::space_e::M);
        const ImVec2 size = {std::floor(std::min(g.options.size.x * scale, (canvas_max.x - canvas_min.x) * MOST)),
                             std::floor(std::min(g.options.size.y * scale, (canvas_max.y - canvas_min.y) * MOST))};
        g.covered = {size.x + margin, size.y + margin};
        if (size.x < 32.0f || size.y < 32.0f) { return; }

        if (!g.world) { make_world(); }
        if (g.effect != effect)
        {
            g.effect = effect;
            restart();
        }
        g.shown = true;
        g.width = static_cast<u32>(size.x);
        g.height = static_cast<u32>(size.y);
        look_t& look = g.looks[effect.guid];

        const ImVec2 min = {std::floor(canvas_max.x - margin - size.x), std::floor(canvas_max.y - margin - size.y)};
        const ImVec2 max = {min.x + size.x, min.y + size.y};
        ImGui::SetCursorScreenPos(min);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0f, 0.0f});
        ImGui::BeginChild("##effect_preview", size, ImGuiChildFlags_AlwaysUseWindowPadding,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                              ImGuiWindowFlags_NoNavInputs);
        ImGui::PopStyleVar();

        ImGui::SetNextItemAllowOverlap();
        ImGui::InvisibleButton("##view", size,
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                                   ImGuiButtonFlags_MouseButtonMiddle);
        preview::drag_orbit(look.orbit);
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
        {
            look = {.raised = look.raised};
        }
        if (ImGui::IsItemActive() && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) { pan(look); }

        ImDrawList* draw = ImGui::GetWindowDrawList();
        const f32 rounding = theme::radius(theme::radius_e::MEDIUM);
        const u32 image = frame::get_target_texture_id(OUTPUT);
        if (image != renderer::BINDLESS_NONE)
        {
            draw->AddImageRounded((ImTextureID)(intptr_t)image, min, max, {0.0f, 0.0f}, {1.0f, 1.0f}, IM_COL32_WHITE,
                                  rounding);
        }
        else
        {
            draw->AddRectFilled(min, max, ImGui::GetColorU32(ImGuiCol_FrameBg), rounding);
        }
        draw->AddRect(min, max, theme::color(theme::color_e::BORDER_ELEVATED), rounding);

        const f32 pad = theme::space(theme::space_e::XS);
        ImGui::SetCursorScreenPos({min.x + ImGui::GetFrameHeight() * 0.6f + pad, min.y + pad});
        draw_buttons(look);
        draw_grip(min, size, scale);

        const std::string alive = particle_edit::alive_text(*g.world);
        const ImVec2 text = ImGui::CalcTextSize(alive.c_str());
        const ImVec2 at = {max.x - text.x - 3.0f * pad, max.y - text.y - 2.0f * pad};
        draw_backing({at.x - pad, at.y}, {at.x + text.x + pad, at.y + text.y});
        draw->AddText(at, theme::color(theme::color_e::TEXT_SECONDARY), alive.c_str());
        ImGui::EndChild();
    }

    void update()
    {
        if (!std::exchange(g.shown, false))
        {
            restart();
            g.effect = {};
            return;
        }

        if (g.lit != g.options.light)
        {
            g.lit = g.options.light;
            preview::set_rig(*g.world, rig());
        }
        const f64 dt = g.paused ? 0.0 : std::min(time::get_dt(), static_cast<f64>(world_t::MAX_FRAME_DT));
        const look_t& look = g.looks[g.effect.guid];
        vec3 at = {0.0f, look.raised ? RAISED : 0.0f, 0.0f};
        if (g.moving)
        {
            g.moved += dt;
            const f32 turn = static_cast<f32>(std::fmod(g.moved / ROUND, 1.0)) * 2.0f * std::numbers::pi_v<f32>;
            at = at + vec3{std::cos(turn), 0.0f, std::sin(turn)} * CIRCLE;
        }
        g.source.get<transform_t>().local_position = at;
        g.wind.set_enabled(g.windy);
        g.source.get<particle_source_t>().effect.handle = g.effect;
        particles::detail::preview(*g.world, {&g.source.id, 1}, dt);
        g.world->update();

        frame::submit_output_target(OUTPUT, {g.width, g.height}, VIEW);
        frame::submit_view(VIEW, view_of(look));
    }
} // namespace tau::editor::effect_preview
