#include "main_menu_bar.h"

#include "imgui.h"
#include "tau-editor/commands.h"
#include "tau-editor/history.h"
#include "tau-editor/prefab_stage.h"
#include "tau/rhi/renderdoc.h"

#include <string>

namespace tau::editor::panels
{
    void draw_main_menu_bar(world_t&, editor_context_t& ctx)
    {
        using commands::command_e;

        if (!ImGui::BeginMainMenuBar()) { return; }

        if (ImGui::BeginMenu("File"))
        {
            commands::menu_item(ctx, command_e::PROJECT_MANAGER);

            ImGui::Separator();
            commands::menu_item(ctx, command_e::NEW_SCENE);
            commands::menu_item(ctx, command_e::OPEN_SCENE);

            ImGui::Separator();
            commands::menu_item(ctx, command_e::SAVE);
            commands::menu_item(ctx, command_e::SAVE_SCENE_AS);
            if (prefab_stage::is_open()) { commands::menu_item(ctx, command_e::CLOSE_PREFAB); }

            ImGui::Separator();
            commands::menu_item(ctx, command_e::QUIT, "Exit");
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit"))
        {
            const std::string undo = history::can_undo() ? "Undo " + std::string(history::undo_label()) : "Undo";
            const std::string redo = history::can_redo() ? "Redo " + std::string(history::redo_label()) : "Redo";
            commands::menu_item(ctx, command_e::UNDO, undo.c_str());
            commands::menu_item(ctx, command_e::REDO, redo.c_str());

            ImGui::Separator();
            commands::menu_item(ctx, command_e::SETTINGS);
            commands::menu_item(ctx, command_e::PROJECT_SETTINGS);
            commands::menu_item(ctx, command_e::GRAPHICS_SETTINGS);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Entity"))
        {
            commands::menu_item(ctx, command_e::CREATE_ENTITY);
            commands::menu_item(ctx, command_e::DUPLICATE_ENTITIES);
            commands::menu_item(ctx, command_e::RENAME_ENTITY);
            commands::menu_item(ctx, command_e::DELETE_ENTITIES);

            ImGui::Separator();
            commands::menu_item(ctx, command_e::FRAME_SELECTION);
            commands::menu_item(ctx, command_e::DESELECT);

            ImGui::Separator();
            commands::menu_item(ctx, command_e::REVERT_PREFAB);
            commands::menu_item(ctx, command_e::APPLY_PREFAB);
            commands::menu_item(ctx, command_e::UNPACK_PREFAB);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Debug"))
        {
            commands::menu_item(ctx, command_e::CAPTURE_GPU_FRAME,
                                renderer::renderdoc::active() ? nullptr : "Capture GPU Frame (needs RenderDoc)");
            ImGui::Separator();
            commands::menu_item(ctx, command_e::FREEZE_CULLING);
            if (ImGui::IsItemHovered())
            {
                ImGui::SetTooltip(
                    "Keep the culling camera, its Hi-Z and the LOD levels; fly around to see what it drew.");
            }
            commands::menu_item(ctx, command_e::STATS);
            commands::menu_item(ctx, command_e::PROFILER);
            commands::menu_item(ctx, command_e::RENDER_DEBUG);
            ImGui::EndMenu();
        }

        ImGui::EndMainMenuBar();
    }
} // namespace tau::editor::panels
