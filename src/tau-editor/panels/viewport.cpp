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
#include "tau/render/path_trace.h"
#include "tau/render/post/exposure.h"
#include "tau/render/world_grid.h"
#include "tau/rhi/context.h"
#include "tau/rhi/shader_shared.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"

#include <algorithm>
#include <cmath>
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
        // the main view's luminance histogram over EV100: the metered band brighter, the auto range's ends grey, the
        // metered EV yellow, the adapted one white
        void draw_exposure_histogram(ImDrawList* draw, ImVec2 at, const renderer::exposure::stats_t& e)
        {
            constexpr f32 WIDTH = 256.0f;
            constexpr f32 HEIGHT = 56.0f;
            const auto x_of = [&](f32 ev)
            {
                const f32 t = (ev - TAU_EXPOSURE_MIN_EV100) / TAU_EXPOSURE_EV_RANGE;
                return at.x + std::clamp(t, 0.0f, 1.0f) * WIDTH;
            };
            draw->AddRectFilled({at.x - 4.0f, at.y - 2.0f}, {at.x + WIDTH + 4.0f, at.y + HEIGHT + 14.0f},
                                IM_COL32(0, 0, 0, 160), 3.0f);
            u32_t most = 1;
            for (const u32_t b : e.bins) { most = std::max(most, b); }
            const f32 low = e.meter_low * static_cast<f32>(e.samples);
            const f32 high = e.meter_high * static_cast<f32>(e.samples);
            f32 below = 0.0f;
            const f32 bar = WIDTH / static_cast<f32>(TAU_EXPOSURE_BINS);
            for (u32_t i = 0; i < TAU_EXPOSURE_BINS; i++)
            {
                const f32 c = static_cast<f32>(e.bins[i]);
                const bool metered = below + c > low && below < high;
                below += c;
                if (e.bins[i] == 0) { continue; }
                // square root: the few bright pixels stay visible next to a full bin
                const f32 h = std::sqrt(c / static_cast<f32>(most)) * HEIGHT;
                const f32 x = at.x + static_cast<f32>(i) * bar;
                draw->AddRectFilled({x, at.y + HEIGHT - h}, {x + bar, at.y + HEIGHT},
                                    metered ? IM_COL32(120, 190, 255, 230) : IM_COL32(90, 110, 140, 200));
            }
            for (const f32 ev : {e.min_ev100, e.max_ev100})
            {
                draw->AddLine({x_of(ev), at.y}, {x_of(ev), at.y + HEIGHT}, IM_COL32(150, 150, 150, 200));
            }
            draw->AddLine({x_of(e.target), at.y}, {x_of(e.target), at.y + HEIGHT}, IM_COL32(255, 210, 60, 255), 2.0f);
            draw->AddLine({x_of(e.ev100), at.y}, {x_of(e.ev100), at.y + HEIGHT}, IM_COL32(255, 255, 255, 255));
            char label[64];
            std::snprintf(label, sizeof(label), "EV100 %.0f", TAU_EXPOSURE_MIN_EV100);
            draw->AddText({at.x, at.y + HEIGHT}, IM_COL32(200, 200, 200, 200), label);
            std::snprintf(label, sizeof(label), "%.0f", TAU_EXPOSURE_MIN_EV100 + TAU_EXPOSURE_EV_RANGE);
            draw->AddText({at.x + WIDTH - ImGui::CalcTextSize(label).x, at.y + HEIGHT}, IM_COL32(200, 200, 200, 200),
                          label);
        }

        // phase 0 + phase 1 counts, top left of the scene view
        void draw_cull_stats(ImVec2 at)
        {
            const renderer::geometry_cull::stats_t s = renderer::geometry_cull::stats();
            char text[512];
            if (!s.valid) { std::snprintf(text, sizeof(text), "culling: nothing drawn"); }
            else
            {
                std::snprintf(text, sizeof(text),
                              "%sinstances %u + %u  clusters %u + %u  triangles %.2fM + %.2fM  held back %u / %u%s",
                              s.frozen ? "[frozen] " : "", s.instances[0], s.instances[1], s.clusters[0], s.clusters[1],
                              s.triangles[0] / 1e6, s.triangles[1] / 1e6, s.occluded_instances, s.occluded_clusters,
                              s.overflow > 0 ? "  OVERFLOW" : "");
            }
            const renderer::world_grid::stats_t l = renderer::world_grid::stats(renderer::world_grid::grid_e::LIGHTS);
            if (l.valid)
            {
                const std::size_t used = std::strlen(text);
                std::snprintf(text + used, sizeof(text) - used, "\nlight slots %u  most in a cell %u%s",
                              renderer::light_grid::slots(), l.most_in_cell,
                              l.overflow_cells > 0 ? "  CELL OVERFLOW" : "");
            }
            for (const renderer::world_grid::grid_e grid :
                 {renderer::world_grid::grid_e::DECALS, renderer::world_grid::grid_e::REFL_PROBES})
            {
                const renderer::world_grid::stats_t gs = renderer::world_grid::stats(grid);
                if (!gs.valid || gs.overflow_cells == 0) { continue; }
                const std::size_t used = std::strlen(text);
                std::snprintf(text + used, sizeof(text) - used, "\n%s: %u cells over %u (most %u)",
                              renderer::world_grid::name(grid), gs.overflow_cells, renderer::world_grid::cap(grid),
                              gs.most_in_cell);
            }
            const renderer::light_shadows::stats_t ls = renderer::light_shadows::stats();
            if (ls.valid)
            {
                const std::size_t used = std::strlen(text);
                std::snprintf(text + used, sizeof(text) - used,
                              "\nlocal shadows %u / %u lights  faces %u  pending %u frames  moving %u", ls.shadowed,
                              ls.candidates, ls.faces, ls.pending, ls.moving);
            }
            const renderer::exposure::stats_t& ex = renderer::exposure::stats();
            if (ex.valid)
            {
                const std::size_t used = std::strlen(text);
                if (ex.is_auto)
                {
                    std::snprintf(text + used, sizeof(text) - used, "\nexposure auto  EV100 %.2f  metered %.2f  x%.4g",
                                  ex.ev100, ex.target, ex.exposure);
                }
                else
                {
                    std::snprintf(text + used, sizeof(text) - used, "\nexposure fixed  EV100 %.2f  x%.4g", ex.ev100,
                                  ex.exposure);
                }
            }
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImVec2 pos = {at.x + 8.0f, at.y + 8.0f};
            const ImVec2 size = ImGui::CalcTextSize(text);
            draw->AddRectFilled({pos.x - 4.0f, pos.y - 2.0f}, {pos.x + size.x + 4.0f, pos.y + size.y + 2.0f},
                                IM_COL32(0, 0, 0, 160), 3.0f);
            draw->AddText(pos, IM_COL32(255, 255, 255, 230), text);
            if (ex.valid && ex.is_auto && ex.samples > 0)
            {
                draw_exposure_histogram(draw, {pos.x, pos.y + size.y + 10.0f}, ex);
            }
        }

        // the path tracer's progress, bottom left of the scene view
        void draw_path_trace_label(ImVec2 at, ImVec2 size)
        {
            const renderer::path_trace::stats_t s = renderer::path_trace::stats();
            if (!s.valid) { return; }
            char text[96];
            std::snprintf(text, sizeof(text), "path traced  %u / %u spp%s", s.samples, s.max_samples,
                          s.samples >= s.max_samples ? "  (done)" : "");
            ImDrawList* draw = ImGui::GetWindowDrawList();
            const ImVec2 extent = ImGui::CalcTextSize(text);
            const ImVec2 pos = {at.x + 8.0f, at.y + size.y - extent.y - 8.0f};
            draw->AddRectFilled({pos.x - 4.0f, pos.y - 2.0f}, {pos.x + extent.x + 4.0f, pos.y + extent.y + 2.0f},
                                IM_COL32(0, 0, 0, 160), 3.0f);
            draw->AddText(pos, IM_COL32(255, 255, 255, 230), text);
        }
    } // namespace

    void draw_viewport(world_t& world, editor_context_t& ctx)
    {
        // a tab docked over the viewport hides it
        ctx.is_viewport_hovered = false;
        ctx.is_viewport_focused = false;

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
                if (ctx.debug_view == renderer::frame::debug_view_e::PATH_TRACED)
                {
                    draw_path_trace_label(viewport_pos, viewport_size);
                }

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