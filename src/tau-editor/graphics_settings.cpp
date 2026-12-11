#include "graphics_settings.h"

#include "imgui.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/panels/inspector.h"
#include "tau/reflection.h"
#include "tau/render/settings.h"

#include <string>

namespace tau::editor::graphics_settings
{
    namespace
    {
        void draw_settings(world_t& world, editor_context_t& ctx)
        {
            if (!ctx.show_graphics_settings) { return; }
            ImGui::SetNextWindowSize(ImVec2(380.0f, 320.0f), ImGuiCond_FirstUseEver);
            if (ImGui::Begin("Graphics Settings", &ctx.show_graphics_settings))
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
                ImGui::TextDisabled("Field edits last until the preset changes.");
                ImGui::Separator();

                renderer::graphics_settings_t value = renderer::settings::get();
                if (panels::draw_fields(world, reflection::ref_of(value))) { renderer::settings::set(value); }
            }
            ImGui::End();
        }

        void draw_debug(world_t& world, editor_context_t& ctx)
        {
            if (!ctx.show_render_debug) { return; }
            ImGui::SetNextWindowSize(ImVec2(380.0f, 320.0f), ImGuiCond_FirstUseEver);
            if (ImGui::Begin("Render Debug", &ctx.show_render_debug))
            {
                renderer::render_debug_t value = renderer::settings::debug();
                if (panels::draw_fields(world, reflection::ref_of(value))) { renderer::settings::set(value); }
            }
            ImGui::End();
        }
    } // namespace

    void draw(world_t& world, editor_context_t& ctx)
    {
        draw_settings(world, ctx);
        draw_debug(world, ctx);
    }
} // namespace tau::editor::graphics_settings
