#include "graphics_settings.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/panels/inspector.h"
#include "tau/reflection.h"
#include "tau/render/settings.h"

#include <string>
#include <utility>

namespace tau::editor::graphics_settings
{
    namespace
    {
        struct window_t
        {
            bool open = false;
            // brought to the front by its command
            bool focus = false;
        };

        window_t g_settings;
        window_t g_debug;

        void toggle(window_t& window) { window = {!window.open, !window.open}; }

        void draw_settings(world_t& world)
        {
            if (!g_settings.open) { return; }
            ImGui::SetNextWindowSize(ImVec2(380.0f, 320.0f), ImGuiCond_FirstUseEver);
            if (std::exchange(g_settings.focus, false)) { ImGui::SetNextWindowFocus(); }
            if (ImGui::Begin("Graphics Settings", &g_settings.open))
            {
                const std::string current(renderer::settings::preset());
                if (ImGui::BeginCombo("Preset", current.c_str()))
                {
                    for (const std::string& name : renderer::settings::presets())
                    {
                        if (ImGui::Selectable(name.c_str(), name == current))
                        {
                            renderer::settings::select_preset(name);
                        }
                    }
                    ImGui::EndCombo();
                }
                ImGui::TextDisabled("Edits stay over the preset; a pick resets the fields presets set.");
                ImGui::Separator();

                renderer::graphics_settings_t value = renderer::settings::get();
                if (panels::draw_fields(world, reflection::ref_of(value))) { renderer::settings::set(value); }
            }
            ImGui::End();
        }

        void draw_debug(world_t& world)
        {
            if (!g_debug.open) { return; }
            ImGui::SetNextWindowSize(ImVec2(380.0f, 320.0f), ImGuiCond_FirstUseEver);
            if (std::exchange(g_debug.focus, false)) { ImGui::SetNextWindowFocus(); }
            if (ImGui::Begin("Render Debug", &g_debug.open))
            {
                renderer::render_debug_t value = renderer::settings::debug();
                if (panels::draw_fields(world, reflection::ref_of(value))) { renderer::settings::set_debug(value); }
            }
            ImGui::End();
        }
    } // namespace

    void init()
    {
        using commands::command_e;
        using commands::request_t;

        commands::set(command_e::GRAPHICS_SETTINGS,
                      {.id = "graphics_settings",
                       .label = "Graphics Settings",
                       .checked = [](const editor_context_t&, u32) { return g_settings.open; },
                       .run = [](world_t&, editor_context_t&, const request_t&) { toggle(g_settings); }});
        commands::set(command_e::RENDER_DEBUG,
                      {.id = "render_debug",
                       .label = "Render Debug",
                       .checked = [](const editor_context_t&, u32) { return g_debug.open; },
                       .run = [](world_t&, editor_context_t&, const request_t&) { toggle(g_debug); }});
        commands::set(command_e::FREEZE_CULLING, {.id = "freeze_culling",
                                                  .label = "Freeze Culling",
                                                  .checked = [](const editor_context_t&, u32)
                                                  { return renderer::settings::debug().geometry.freeze; },
                                                  .run =
                                                      [](world_t&, editor_context_t&, const request_t&)
                                                  {
                                                      renderer::render_debug_t debug = renderer::settings::debug();
                                                      debug.geometry.freeze = !debug.geometry.freeze;
                                                      renderer::settings::set_debug(debug);
                                                  }});
    }

    void draw(world_t& world)
    {
        draw_settings(world);
        draw_debug(world);
    }
} // namespace tau::editor::graphics_settings
