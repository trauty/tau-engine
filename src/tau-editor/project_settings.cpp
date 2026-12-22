#include "project_settings.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/import_edit.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/asset.h"
#include "tau/assets/import_settings.h"
#include "tau/log.h"
#include "tau/physics/layers.h"
#include "tau/project.h"
#include "tau/reflection_json.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::project_settings
{
    namespace
    {
        // working copies while the window is open
        project_settings_t g_settings;
        nlohmann::json g_import = nlohmann::json::object();
        physics::layers_t g_layers;
        std::string g_loaded_for;
        bool g_dirty = false;
        bool g_open = false;
        bool g_focus = false;

        void load(const editor_context_t& ctx)
        {
            project_t project;
            g_settings = project_t::load(ctx.project.file, project) ? project.settings : project_settings_t{};
            g_import = import_edit::project_defaults();
            g_layers = physics::project_layers();
            g_loaded_for = ctx.project.file;
            g_dirty = false;
        }

        bool draw_layer_names()
        {
            bool changed = false;
            bool offered_new = false;
            for (u32 slot = 0; slot < physics::MAX_LAYERS; slot++)
            {
                std::string& name = g_layers.names[slot];
                // the named slots and the first free one
                if (name.empty())
                {
                    if (offered_new) { continue; }
                    offered_new = true;
                }

                char buffer[64];
                std::snprintf(buffer, sizeof(buffer), "%s", name.c_str());
                ImGui::PushID(static_cast<i32>(slot));
                ImGui::AlignTextToFramePadding();
                ImGui::Text("%2u", slot);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::InputTextWithHint("##name", name.empty() ? "New layer" : "", buffer, sizeof(buffer)))
                {
                    // slot 0 keeps a name; an unnamed slot collides with every layer
                    if (slot != 0 || buffer[0] != '\0')
                    {
                        name = buffer;
                        if (name.empty())
                        {
                            for (u32 other = 0; other < physics::MAX_LAYERS; other++)
                            {
                                g_layers.set_collide(slot, other, true);
                            }
                        }
                        changed = true;
                    }
                }
                if (!name.empty() && std::count(g_layers.names.begin(), g_layers.names.end(), name) > 1)
                {
                    ImGui::TextColored(theme::color_vec(theme::color_e::ERROR_TEXT), "Another slot has this name");
                }
                ImGui::PopID();
            }
            return changed;
        }

        // the lower triangle over the named slots
        bool draw_layer_matrix()
        {
            std::vector<u32> named;
            for (u32 slot = 0; slot < physics::MAX_LAYERS; slot++)
            {
                if (!g_layers.names[slot].empty()) { named.push_back(slot); }
            }

            bool changed = false;
            const ImGuiTableFlags flags =
                ImGuiTableFlags_Borders | ImGuiTableFlags_ScrollX | ImGuiTableFlags_SizingFixedFit;
            const ImVec2 size(0.0f, ImGui::GetFrameHeightWithSpacing() * (static_cast<f32>(named.size()) + 2.0f));
            if (!ImGui::BeginTable("##collide", static_cast<i32>(named.size()) + 1, flags, size)) { return false; }

            ImGui::TableSetupColumn("");
            for (const u32 slot : named) { ImGui::TableSetupColumn(g_layers.names[slot].c_str()); }
            ImGui::TableHeadersRow();
            for (size_t row = 0; row < named.size(); row++)
            {
                const u32 a = named[row];
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(g_layers.names[a].c_str());
                for (size_t column = 0; column <= row; column++)
                {
                    const u32 b = named[column];
                    ImGui::TableNextColumn();
                    ImGui::PushID(static_cast<i32>(a * physics::MAX_LAYERS + b));
                    bool collide = g_layers.collide(a, b);
                    if (widgets::checkbox("##c", &collide))
                    {
                        g_layers.set_collide(a, b, collide);
                        changed = true;
                    }
                    if (ImGui::IsItemHovered())
                    {
                        ImGui::SetTooltip("%s / %s", g_layers.names[a].c_str(), g_layers.names[b].c_str());
                    }
                    ImGui::PopID();
                }
            }
            ImGui::EndTable();
            return changed;
        }

        void draw_import_defaults(world_t& world)
        {
            ImGui::TextDisabled("Under every asset's own import settings; assets follow a changed default.");

            for (const asset_type_t& type : assets::types())
            {
                if (type.import_type == 0) { continue; }

                const reflection::type_t* settings_type = import_settings::type_of(type.id);
                if (!settings_type) { continue; }

                const std::string key(type.key);
                ImGui::PushID(key.c_str());
                if (ImGui::TreeNodeEx(std::string(type.display_name).c_str(), ImGuiTreeNodeFlags_DefaultOpen))
                {
                    const reflection::value_t defaults(settings_type);
                    reflection::value_t value = defaults;
                    if (g_import.contains(key)) { reflection_json::apply(value.ref(), g_import[key]); }

                    if (panels::draw_fields(world, value.ref()))
                    {
                        nlohmann::json layer = import_settings::meta_object(value.cref(), defaults.cref());
                        if (layer.empty()) { g_import.erase(key); }
                        else
                        {
                            g_import[key] = std::move(layer);
                        }
                        g_dirty = true;
                    }
                    ImGui::TreePop();
                }
                ImGui::PopID();
            }
        }

        void save(const editor_context_t& ctx)
        {
            if (!project_t::set_settings(ctx.project.file, g_settings) ||
                !project_t::set_import_defaults(ctx.project.file, g_import) ||
                !project_t::set_physics_layers(ctx.project.file, g_layers))
            {
                return;
            }

            // the file as written: what a Play and the next cook see
            project_t project;
            if (project_t::load(ctx.project.file, project)) { project::apply(project); }
            import_edit::set_project_defaults(g_import);
            g_dirty = false;
            TAU_LOG_INFO("PROJECT", "Saved the project settings of {}", ctx.project.file);
        }
    } // namespace

    void init()
    {
        commands::set(commands::command_e::PROJECT_SETTINGS,
                      {.id = "project_settings",
                       .label = "Project Settings",
                       .enabled = [](const editor_context_t& ctx) { return ctx.project.loaded; },
                       .checked = [](const editor_context_t&, u32) { return g_open; },
                       .run =
                           [](world_t&, editor_context_t&, const commands::request_t&)
                       {
                           g_open = !g_open;
                           g_focus = g_open;
                       }});
    }

    void draw(world_t& world, editor_context_t& ctx)
    {
        if (!g_open) { return; }
        if (!ctx.project.loaded)
        {
            g_open = false;
            return;
        }
        if (g_loaded_for != ctx.project.file) { load(ctx); }

        ImGui::SetNextWindowSize(ImVec2(420.0f, 360.0f), ImGuiCond_FirstUseEver);
        const std::string title = std::string("Project Settings") + (g_dirty ? "*" : "") + "###project_settings";
        if (std::exchange(g_focus, false)) { ImGui::SetNextWindowFocus(); }
        if (ImGui::Begin(title.c_str(), &g_open))
        {
            const bool editing = ctx.mode == editor_mode_e::EDIT;

            ImGui::BeginDisabled(!g_dirty || !editing);
            if (ImGui::Button("Save")) { save(ctx); }
            ImGui::SameLine();
            if (ImGui::Button("Revert")) { load(ctx); }
            ImGui::EndDisabled();

            if (widgets::collapsing_header("Runtime", ImGuiTreeNodeFlags_DefaultOpen))
            {
                ImGui::TextDisabled("What the game runs with; standalone builds take them from the cook.");
                ImGui::BeginDisabled(!editing);
                if (panels::draw_fields(world, reflection::ref_of(g_settings))) { g_dirty = true; }
                ImGui::EndDisabled();
            }

            if (widgets::collapsing_header("Import Defaults", ImGuiTreeNodeFlags_DefaultOpen))
            {
                ImGui::BeginDisabled(!editing);
                draw_import_defaults(world);
                ImGui::EndDisabled();
            }

            if (widgets::collapsing_header("Physics Layers"))
            {
                ImGui::TextDisabled("Colliders keep a slot's number; each Play starts from these.");
                ImGui::BeginDisabled(!editing);
                if (draw_layer_names()) { g_dirty = true; }
                ImGui::Spacing();
                ImGui::TextUnformatted("Collide");
                if (draw_layer_matrix()) { g_dirty = true; }
                ImGui::EndDisabled();
            }
        }
        ImGui::End();
    }

    void set_audio_mixer(const editor_context_t& ctx, const std::string& path)
    {
        project_t project;
        if (!project_t::load(ctx.project.file, project)) { return; }
        project.settings.audio_mixer = path;
        if (!project_t::set_settings(ctx.project.file, project.settings)) { return; }
        project::apply(project);
        // the open window's copy, its other edits stay
        g_settings.audio_mixer = path;
        TAU_LOG_INFO("PROJECT", "The project's audio mixer is {}", path);
    }
} // namespace tau::editor::project_settings
