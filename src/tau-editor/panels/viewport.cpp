#include "viewport.h"

#include "imgui.h"
#include "tau-editor/asset_editors.h"
#include "tau-editor/handle_math.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/asset_browser.h"
#include "tau-editor/picking.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/viewport_input.h"
#include "tau/asset.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/prefab.h"
#include "tau/components/renderer.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/engine.h"
#include "tau/guid.h"
#include "tau/input.h"
#include "tau/render/frame.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/rhi/context.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

namespace tau::editor::panels
{
    namespace
    {
        constexpr f32 MAX_GROUND_DISTANCE = 500.0f;

        vec3 drop_point(const editor_context_t& ctx, vec2 pixel)
        {
            const viewport_input::ray_t ray = viewport_input::ray_through(ctx, pixel);
            vec3 at = ray.origin + ray.direction * 5.0f;

            vec3 hit;
            if (handle_math::ray_plane(ray.origin, ray.direction, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, hit))
            {
                const vec3 to_hit = hit - ray.origin;
                if (dot(to_hit, to_hit) < MAX_GROUND_DISTANCE * MAX_GROUND_DISTANCE) { at = hit; }
            }
            return at;
        }

    } // namespace

    namespace
    {
        struct drop_target_t
        {
            u64_t guid = 0;
            ecs::entity_t entity = ecs::NULL_ENTITY;
            u32_t submesh = 0;
        };

        // the hover pick's renderer and the submesh of its part
        drop_target_t material_target(world_t& world)
        {
            const picking::hover_t h = picking::hover();
            if (!h.valid || !world.registry.valid(h.entity)) { return {}; }
            const mesh_renderer_t* mr = world.registry.try_get<mesh_renderer_t>(h.entity);
            const mesh_t* mesh = mr ? assets::get(mr->mesh) : nullptr;
            if (!mesh || h.part >= mesh->parts.size()) { return {}; }
            return {guid_system::ensure(world.registry, h.entity), h.entity, mesh->parts[h.part].submesh};
        }

        // one undo step; on a prefab instance an override like any inspector edit
        void drop_material(world_t& world, const std::string& vfs, const drop_target_t& target, bool all)
        {
            if (target.guid == 0 || !world.registry.valid(target.entity)) { return; }
            mesh_renderer_t* mr = world.registry.try_get<mesh_renderer_t>(target.entity);
            const mesh_t* mesh = mr ? assets::get(mr->mesh) : nullptr;
            if (!mesh) { return; }
            const history::target_t undo = history::entity_target(target.guid);
            history::begin(world, all ? "Drop material on every slot" : "Drop material", {&undo, 1});
            const asset_t<material_t> material = assets::load<material_t>(vfs);
            if (all) { mr->materials.assign(mesh->submeshes.size(), material); }
            else
            {
                if (mr->materials.size() <= target.submesh) { mr->materials.resize(target.submesh + 1); }
                mr->materials[target.submesh] = material;
            }
            history::end(world);
        }
    } // namespace

    namespace
    {
        // phase 0 + phase 1 counts, top left of the scene view
        void draw_cull_stats(ImVec2 at)
        {
            const renderer::geometry_cull::stats_t s = renderer::geometry_cull::stats();
            char text[256];
            if (!s.valid) { std::snprintf(text, sizeof(text), "culling: nothing drawn"); }
            else
            {
                std::snprintf(text, sizeof(text),
                              "%sinstances %u + %u  clusters %u + %u  triangles %.2fM + %.2fM  held back %u / %u%s",
                              s.frozen ? "[frozen] " : "", s.instances[0], s.instances[1], s.clusters[0], s.clusters[1],
                              s.triangles[0] / 1e6, s.triangles[1] / 1e6, s.occluded_instances, s.occluded_clusters,
                              s.overflow > 0 ? "  OVERFLOW" : "");
            }
            const renderer::light_grid::stats_t l = renderer::light_grid::stats();
            if (l.valid)
            {
                const std::size_t used = std::strlen(text);
                std::snprintf(text + used, sizeof(text) - used, "\nlight slots %u  most in a cell %u%s", l.slots,
                              l.most_in_cell, l.overflow_cells > 0 ? "  CELL OVERFLOW" : "");
            }
            const renderer::light_shadows::stats_t ls = renderer::light_shadows::stats();
            if (ls.valid)
            {
                const std::size_t used = std::strlen(text);
                std::snprintf(text + used, sizeof(text) - used,
                              "\nlocal shadows %u / %u lights  faces %u  pending %u frames  moving %u", ls.shadowed,
                              ls.candidates, ls.faces, ls.pending, ls.moving);
            }
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImVec2 pos = {at.x + 8.0f, at.y + 8.0f};
            const ImVec2 size = ImGui::CalcTextSize(text);
            draw->AddRectFilled({pos.x - 4.0f, pos.y - 2.0f}, {pos.x + size.x + 4.0f, pos.y + size.y + 2.0f},
                                IM_COL32(0, 0, 0, 160), 3.0f);
            draw->AddText(pos, IM_COL32(255, 255, 255, 230), text);
        }
    } // namespace

    void draw_viewport(world_t& world, editor_context_t& ctx)
    {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2{0, 0});
        if (ImGui::Begin("Scene Viewport"))
        {
            ctx.is_viewport_hovered = ImGui::IsWindowHovered();
            ctx.is_viewport_focused = ImGui::IsWindowFocused();

            prefab_stage::draw_bar(world, ctx);

            if (ImGui::GetMousePos().y < ImGui::GetCursorScreenPos().y) { ctx.is_viewport_hovered = false; }

            ImVec2 viewport_size = ImGui::GetContentRegionAvail();
            ImVec2 viewport_pos = ImGui::GetCursorScreenPos();

            if (viewport_size.x > 0.0f && viewport_size.y > 0.0f)
            {
                ctx.viewport_width = (u32_t)viewport_size.x;
                ctx.viewport_height = (u32_t)viewport_size.y;
            }

            ctx.viewport_screen_pos = {viewport_pos.x, viewport_pos.y};
            ctx.viewport_screen_size = {viewport_size.x, viewport_size.y};

            tau::input::set_viewport_offset(viewport_pos.x, viewport_pos.y);
            tau::input::set_viewport_size(viewport_size.x, viewport_size.y);

            u32_t tex_id = tau::renderer::frame::get_target_texture_id("EditorViewport"_h);
            if (tex_id != tau::renderer::BINDLESS_NULL_HANDLE)
            {
                ImGui::Image((ImTextureID)(intptr_t)(tex_id), viewport_size);
                if (ctx.show_cull_stats) { draw_cull_stats(viewport_pos); }

                bool material_drag = false;
                if (ctx.cur_mode == editor_mode_e::EDIT && ImGui::BeginDragDropTarget())
                {
                    const ImGuiPayload* peek = ImGui::GetDragDropPayload();
                    const char* path =
                        peek && peek->IsDataType(ASSET_PAYLOAD) ? static_cast<const char*>(peek->Data) : "";
                    const asset_editors::asset_editor_t* editor = asset_editors::of_path(path);
                    if (editor && editor->type_id == get_type_id<material_t>())
                    {
                        // the submesh under the cursor, picked a few frames behind, outlined until the drop
                        material_drag = true;
                        const ImVec2 mouse = ImGui::GetMousePos();
                        picking::request_hover({mouse.x - viewport_pos.x, mouse.y - viewport_pos.y});
                        const bool all = ImGui::GetIO().KeyShift;
                        const drop_target_t target = material_target(world);
                        if (target.guid != 0) { ctx.slot_highlight = {target.guid, target.submesh, all}; }
                        if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ASSET_PAYLOAD))
                        {
                            drop_material(world, static_cast<const char*>(payload->Data), target, all);
                        }
                    }
                    else if (editor && editor->drop_in_viewport)
                    {
                        if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(ASSET_PAYLOAD))
                        {
                            const ImVec2 mouse = ImGui::GetMousePos();
                            const vec2 pixel = {mouse.x - viewport_pos.x, mouse.y - viewport_pos.y};
                            editor->drop_in_viewport(world, ctx, static_cast<const char*>(payload->Data),
                                                     drop_point(ctx, pixel));
                        }
                    }
                    ImGui::EndDragDropTarget();
                }
                // a later drag starts without an old answer
                static bool was_material_drag = false;
                if (was_material_drag && !material_drag) { picking::clear_hover(); }
                was_material_drag = material_drag;
            }
        }

        ImGui::End();
        ImGui::PopStyleVar();
    }
} // namespace tau::editor::panels