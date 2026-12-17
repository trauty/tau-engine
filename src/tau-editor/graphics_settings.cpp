#include "graphics_settings.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/panels/override_fields.h"
#include "tau-editor/settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/reflection.h"
#include "tau/render/settings.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::graphics_settings
{
    namespace
    {
        using renderer::render_debug_t;

        struct window_t
        {
            bool open = false;
            // brought to the front by its command
            bool focus = false;
        };

        window_t g_settings;
        window_t g_debug;
        // saved once no widget is held: one write per drag
        bool g_dirty = false;

        const render_debug_t DEBUG_DEFAULTS;

        void toggle(window_t& window) { window = {!window.open, !window.open}; }

        bool leaf_differs(const reflection::leaf_t& leaf, const render_debug_t& a, const render_debug_t& b)
        {
            return std::memcmp(reinterpret_cast<const u8*>(&a) + leaf.offset,
                               reinterpret_cast<const u8*>(&b) + leaf.offset, leaf.field->type->size) != 0;
        }

        const reflection::leaf_t* debug_leaf(u32 path)
        {
            for (const reflection::leaf_t& leaf : reflection::type_of<render_debug_t>()->leaves)
            {
                if (leaf.path == path) { return &leaf; }
            }
            return nullptr;
        }

        // "GI / Freeze" for each leaf off its default
        void describe(const reflection::type_t& type, const u8* now, const u8* base, const std::string& prefix,
                      std::string& out)
        {
            for (const reflection::field_t& field : type.fields)
            {
                if (field.accessor()) { continue; }
                const std::string label = prefix + field.label;
                if (field.type->kind == reflection::kind_e::STRUCT)
                {
                    describe(*field.type, now + field.offset, base + field.offset, label + " / ", out);
                }
                else if (std::memcmp(now + field.offset, base + field.offset, field.type->size) != 0)
                {
                    out += label + "\n";
                }
            }
        }

        void edited() { g_dirty = true; }

        void draw_settings(world_t& world, const editor_context_t& ctx)
        {
            if (!g_settings.open) { return; }
            ImGui::SetNextWindowSize(ImVec2(380.0f, 320.0f), ImGuiCond_FirstUseEver);
            if (std::exchange(g_settings.focus, false)) { ImGui::SetNextWindowFocus(); }
            if (ImGui::Begin("Graphics Settings", &g_settings.open))
            {
                if (ctx.mode != editor_mode_e::EDIT)
                {
                    ImGui::TextColored(theme::color_vec(theme::color_e::WARNING_TEXT), "Play: edits revert at Stop.");
                }

                const std::string current(renderer::settings::preset());
                if (ImGui::BeginCombo(widgets::label_column("Preset").c_str(), current.c_str()))
                {
                    for (const std::string& name : renderer::settings::presets())
                    {
                        if (ImGui::Selectable(name.c_str(), name == current))
                        {
                            renderer::settings::select_preset(name);
                            edited();
                        }
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::IsItemHovered())
                {
                    ImGui::SetTooltip("A pick resets the fields presets set but preferences (AA mode, sharpness); the "
                                      "other overrides stay.");
                }

                const size_t count = renderer::settings::overrides().size();
                ImGui::AlignTextToFramePadding();
                ImGui::Text("Overrides: %zu", count);
                ImGui::SameLine();
                ImGui::BeginDisabled(count == 0);
                if (ImGui::SmallButton("Reset All"))
                {
                    renderer::settings::reset_overrides();
                    edited();
                }
                ImGui::EndDisabled();
                ImGui::Separator();

                renderer::graphics_settings_t value = renderer::settings::get();
                if (const std::optional<panels::override_edit_t> edit =
                        panels::draw_overrides(world, reflection::ref_of(value), renderer::settings::overrides(),
                                               renderer::settings::pinned()))
                {
                    if (edit->reset) { renderer::settings::reset_override(edit->path); }
                    else
                    {
                        renderer::settings::set(value);
                    }
                    edited();
                }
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
                render_debug_t value = renderer::settings::debug();

                std::vector<u32> changed;
                for (const reflection::leaf_t& leaf : reflection::type_of<render_debug_t>()->leaves)
                {
                    if (leaf_differs(leaf, value, DEBUG_DEFAULTS)) { changed.push_back(leaf.path); }
                }
                std::ranges::sort(changed);

                ImGui::AlignTextToFramePadding();
                ImGui::Text("Changed: %zu", changed.size());
                ImGui::SameLine();
                ImGui::BeginDisabled(changed.empty());
                if (ImGui::SmallButton("Reset All"))
                {
                    renderer::settings::set_debug(DEBUG_DEFAULTS);
                    edited();
                }
                ImGui::EndDisabled();
                ImGui::Separator();

                if (const std::optional<panels::override_edit_t> edit = panels::draw_overrides(
                        world, reflection::ref_of(value), changed, renderer::settings::debug_pinned()))
                {
                    if (edit->reset)
                    {
                        if (const reflection::leaf_t* leaf = debug_leaf(edit->path))
                        {
                            std::memcpy(reinterpret_cast<u8*>(&value) + leaf->offset,
                                        reinterpret_cast<const u8*>(&DEBUG_DEFAULTS) + leaf->offset,
                                        leaf->field->type->size);
                        }
                    }
                    renderer::settings::set_debug(value);
                    edited();
                }
            }
            ImGui::End();
        }

        bool freeze_pinned()
        {
            constexpr u32 FREEZE = offsetof(render_debug_t, geometry) + offsetof(renderer::geometry_debug_t, freeze);
            for (const reflection::leaf_t& leaf : reflection::type_of<render_debug_t>()->leaves)
            {
                if (leaf.offset != FREEZE) { continue; }
                return std::ranges::binary_search(renderer::settings::debug_pinned(), leaf.path, {},
                                                  &renderer::settings::pin_t::path);
            }
            return false;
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
                                                  .enabled = [](const editor_context_t&) { return !freeze_pinned(); },
                                                  .checked = [](const editor_context_t&, u32)
                                                  { return renderer::settings::debug().geometry.freeze; },
                                                  .run =
                                                      [](world_t&, editor_context_t&, const request_t&)
                                                  {
                                                      render_debug_t debug = renderer::settings::debug();
                                                      debug.geometry.freeze = !debug.geometry.freeze;
                                                      renderer::settings::set_debug(debug);
                                                      settings::save();
                                                  }});
    }

    void draw(world_t& world, const editor_context_t& ctx)
    {
        draw_settings(world, ctx);
        draw_debug(world);

        if (g_dirty && !ImGui::IsAnyItemActive())
        {
            g_dirty = false;
            settings::save();
        }
    }

    u32 debug_changes(std::string* lines)
    {
        const render_debug_t& now = renderer::settings::debug();
        u32 count = 0;
        for (const reflection::leaf_t& leaf : reflection::type_of<render_debug_t>()->leaves)
        {
            if (leaf_differs(leaf, now, DEBUG_DEFAULTS)) { count++; }
        }
        if (lines && count > 0)
        {
            lines->clear();
            describe(*reflection::type_of<render_debug_t>(), reinterpret_cast<const u8*>(&now),
                     reinterpret_cast<const u8*>(&DEBUG_DEFAULTS), "", *lines);
            if (!lines->empty()) { lines->pop_back(); }
        }
        return count;
    }

    void open_debug() { g_debug = {true, true}; }
} // namespace tau::editor::graphics_settings
