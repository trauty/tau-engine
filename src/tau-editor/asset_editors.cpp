#include "asset_editors.h"

#include "imgui.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/preview.h"
#include "tau/assets/clip.h"
#include "tau/assets/material.h"
#include "tau/assets/mesh.h"
#include "tau/assets/model.h"
#include "tau/assets/prefab.h"
#include "tau/assets/scene.h"
#include "tau/assets/shader.h"
#include "tau/assets/skeleton.h"
#include "tau/assets/texture.h"
#include "tau/components/renderer.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/entity.h"
#include "tau/guid.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace tau::editor::asset_editors
{
    namespace
    {
        std::vector<asset_editor_t> g_editors;

        // texture

        void texture_inspector(world_t&, editor_context_t&, const std::string&, asset_handle_t handle)
        {
            const texture_t* tex = assets::get(asset_t<texture_t>{handle});
            if (!tex) { return; }

            ImGui::Text(tex->cube ? "6 x %d x %d (HDRI)" : "%d x %d", tex->width, tex->height);
            const f32 width = std::min(ImGui::GetContentRegionAvail().x, 512.0f);
            if (tex->cube)
            {
                // a cross whose middle row reads like the equirect (-X, -Z, +X, +Z), seen from inside: Vulkan's
                // faces mirrored
                struct cell_t
                {
                    u32 face;
                    f32 col, row;
                    ImVec2 uv0, uv1;
                };
                const cell_t cells[6] = {
                    {1, 0, 1, {1, 0}, {0, 1}},
                    {5, 1, 1, {1, 0}, {0, 1}},
                    {0, 2, 1, {1, 0}, {0, 1}},
                    {4, 3, 1, {1, 0}, {0, 1}},
                    {2, 1, 0, {0, 1}, {1, 0}},
                    {3, 1, 2, {0, 1}, {1, 0}},
                };
                const f32 side = width / 4.0f;
                const ImVec2 at = ImGui::GetCursorScreenPos();
                for (const cell_t& c : cells)
                {
                    ImGui::SetCursorScreenPos(ImVec2(at.x + c.col * side, at.y + c.row * side));
                    ImGui::Image((ImTextureID)(intptr_t)tex->face_bindless[c.face].index, ImVec2(side, side), c.uv0,
                                 c.uv1);
                }
                ImGui::SetCursorScreenPos(at);
                ImGui::Dummy(ImVec2(width, 3.0f * side));
            }
            else if (tex->width > 0)
            {
                ImGui::Image((ImTextureID)(intptr_t)tex->bindless_id,
                             ImVec2(width, width * static_cast<f32>(tex->height) / static_cast<f32>(tex->width)));
            }
        }

        const texture_t* texture_image(asset_handle_t handle)
        {
            const texture_t* tex = assets::get(asset_t<texture_t>{handle});
            return tex && tex->width > 0 ? tex : nullptr;
        }

        preview::subject_t texture_subject(const std::string& vfs)
        { return {.asset = assets::load_async<texture_t>(vfs).handle, .image = &texture_image}; }

        // mesh

        preview::subject_t mesh_subject(const std::string& vfs)
        { return {.asset = assets::load_async<mesh_t>(vfs).handle, .spawn = &preview::spawn_mesh}; }

        void place_mesh(world_t& world, editor_context_t& ctx, const std::string& vfs, const vec3& at)
        {
            const u64 guid = guid::generate();
            const history::target_t target = history::entity_target(guid);
            const std::string name = std::filesystem::path(vfs).stem().string();
            history::begin(world, "Create " + name, {&target, 1});

            const entity_ref_t entity = entity::create(world, name, guid);
            entity.get<transform_t>().local_position = at;
            entity.add<mesh_renderer_t>().mesh = assets::load<mesh_t>(vfs);

            if (const ecs::entity_t root = prefab_stage::root(world); root != ecs::NULL_ENTITY)
            {
                entity.set_parent(entity.other(root), true);
            }

            ctx.selection.set(guid);
            history::end(world);
        }

        std::vector<std::string> material_slots(reflection::cref_t instance)
        {
            const mesh_renderer_t* renderer = instance.as<mesh_renderer_t>();
            const mesh_t* mesh = renderer ? assets::get(renderer->mesh) : nullptr;
            if (!mesh) { return {}; }

            std::vector<std::string> labels;
            for (size_t i = 0; i < mesh->submeshes.size(); i++)
            {
                const std::string& name = mesh->submeshes[i].material_name;
                labels.push_back(name.empty() ? "Submesh " + std::to_string(i) : name);
            }
            return labels;
        }

        std::string model_prefab(const std::string& vfs)
        {
            const model_t* model = assets::get(assets::load<model_t>(vfs));
            if (!model) { return {}; }
            for (const model_sub_asset_t& sub : model->sub_assets)
            {
                if (sub.type_id == get_type_id<prefab_t>()) { return vfs + "/" + sub.name; }
            }
            return {};
        }

        // its prefab part, found without loading the model
        preview::subject_t model_subject(const std::string& vfs)
        {
            for (const auto& [path, guid] : assets::locations(vfs + "/"))
            {
                if (assets::path_is(path, get_type_id<prefab_t>()))
                {
                    return {.asset = assets::load_async<prefab_t>(path).handle, .spawn = &preview::spawn_prefab};
                }
            }
            return {};
        }

        void place_model(world_t& world, editor_context_t& ctx, const std::string& vfs, const vec3& at)
        {
            const std::string prefab = model_prefab(vfs);
            if (!prefab.empty()) { prefab_edit::instantiate(world, ctx, prefab, ecs::NULL_ENTITY, &at); }
        }

        bool reload_model(world_t& world, const std::string& vfs)
        {
            const bool ok = assets::reload(vfs);

            const auto order = [](const std::string& path)
            {
                const asset_type_t* type = assets::type_by_path(path);
                const u64 id = type ? type->id : 0;
                if (id == get_type_id<texture_t>()) { return 0; }
                if (id == get_type_id<material_t>()) { return 1; }
                if (id == get_type_id<prefab_t>()) { return 3; }
                return 2;
            };

            std::vector<std::string> parts;
            for (const auto& [path, guid] : assets::locations(vfs + "/"))
            {
                if (assets::find(path).is_valid()) { parts.push_back(path); }
            }
            std::stable_sort(parts.begin(), parts.end(),
                             [&](const std::string& a, const std::string& b) { return order(a) < order(b); });

            for (const std::string& part : parts)
            {
                const asset_editor_t* editor = of_path(part);
                if (editor && editor->reload) { editor->reload(world, part); }
                else
                {
                    assets::reload(part);
                }
            }
            return ok;
        }

        void drop_model_on(world_t& world, editor_context_t& ctx, const std::string& vfs, ecs::entity_t parent)
        {
            const std::string prefab = model_prefab(vfs);
            if (!prefab.empty()) { prefab_edit::instantiate(world, ctx, prefab, parent, nullptr); }
        }

        // scene: only the project's open in the editor

        void open_scene(world_t&, editor_context_t&, const std::string& vfs)
        {
            if (asset_files::rel_of(vfs).empty()) { return; }
            commands::push(commands::command_e::LOAD_SCENE, asset_files::source_of(vfs).string());
        }

        void scene_inspector(world_t& world, editor_context_t& ctx, const std::string& vfs, asset_handle_t)
        {
            if (!asset_files::rel_of(vfs).empty() && ImGui::Button("Open Scene")) { open_scene(world, ctx, vfs); }
        }

        // the paths whose editor has the hook
        template <typename Hook>
        std::vector<std::pair<const std::string*, Hook>> with_hook(std::span<const std::string> paths,
                                                                   Hook asset_editor_t::* hook)
        {
            std::vector<std::pair<const std::string*, Hook>> out;
            for (const std::string& path : paths)
            {
                const asset_editor_t* editor = of_path(path);
                if (editor && editor->*hook) { out.emplace_back(&path, editor->*hook); }
            }
            return out;
        }

        // each drop selects what it made
        template <typename Drop>
        void drop_all(world_t& world, editor_context_t& ctx, size_t count, Drop&& drop)
        {
            if (count <= 1)
            {
                if (count == 1) { drop(0); }
                return;
            }
            history::begin_group("Drop " + std::to_string(count) + " Assets");
            std::vector<u64> made;
            for (size_t i = 0; i < count; i++)
            {
                const u64 version = ctx.selection.version();
                drop(i);
                if (ctx.selection.version() != version && ctx.selection.primary() != 0)
                {
                    made.push_back(ctx.selection.primary());
                }
            }
            if (!made.empty()) { ctx.selection.assign(made); }
            history::end_group(world);
        }
    } // namespace

    bool can_drop_in_viewport(std::span<const std::string> paths)
    { return !with_hook(paths, &asset_editor_t::drop_in_viewport).empty(); }

    void drop_in_viewport(world_t& world, editor_context_t& ctx, std::span<const std::string> paths, const vec3& at)
    {
        const auto drops = with_hook(paths, &asset_editor_t::drop_in_viewport);
        drop_all(world, ctx, drops.size(), [&](size_t i) { drops[i].second(world, ctx, *drops[i].first, at); });
    }

    bool can_drop_on_entity(std::span<const std::string> paths)
    { return !with_hook(paths, &asset_editor_t::drop_on_entity).empty(); }

    void drop_on_entity(world_t& world, editor_context_t& ctx, std::span<const std::string> paths, ecs::entity_t parent)
    {
        const auto drops = with_hook(paths, &asset_editor_t::drop_on_entity);
        drop_all(world, ctx, drops.size(), [&](size_t i) { drops[i].second(world, ctx, *drops[i].first, parent); });
    }

    void add(const asset_editor_t& editor)
    {
        const auto it = std::find_if(g_editors.begin(), g_editors.end(),
                                     [&](const asset_editor_t& e) { return e.type_id == editor.type_id; });
        if (it != g_editors.end()) { *it = editor; }
        else
        {
            g_editors.push_back(editor);
        }
    }

    const asset_editor_t* of(u64 type_id)
    {
        const auto it = std::find_if(g_editors.begin(), g_editors.end(),
                                     [&](const asset_editor_t& e) { return e.type_id == type_id; });
        return it != g_editors.end() ? &*it : nullptr;
    }

    const asset_editor_t* of_path(std::string_view path)
    {
        const asset_type_t* type = assets::type_by_path(path);
        return type ? of(type->id) : nullptr;
    }

    std::span<const asset_editor_t> all() { return g_editors; }

    void register_builtin(editor_context_t&)
    {
        panels::add_slot_labels(reflection::type_hash<mesh_renderer_t>(), hash_string("materials"), &material_slots);

        add({
            .type_id = get_type_id<texture_t>(),
            .color = IM_COL32(90, 150, 210, 255),
            .load_when_inspected = true,
            .draw_inspector = &texture_inspector,
            .subject = &texture_subject,
        });
        add({
            .type_id = get_type_id<mesh_t>(),
            .color = IM_COL32(120, 190, 110, 255),
            .subject = &mesh_subject,
            .drop_in_viewport = &place_mesh,
        });
        add({
            .type_id = get_type_id<model_t>(),
            .color = IM_COL32(150, 200, 120, 255),
            .subject = &model_subject,
            .drop_in_viewport = &place_model,
            .drop_on_entity = &drop_model_on,
            .reload = &reload_model,
        });
        add({
            .type_id = get_type_id<skeleton_t>(),
            .color = IM_COL32(200, 160, 220, 255),
        });
        add({
            .type_id = get_type_id<clip_t>(),
            .color = IM_COL32(220, 180, 120, 255),
        });
        add({
            .type_id = get_type_id<shader_t>(),
            .color = IM_COL32(200, 200, 90, 255),
        });
        add({
            .type_id = get_type_id<scene_t>(),
            .color = IM_COL32(170, 110, 200, 255),
            .create_label = "Scene",
            .create = &asset_files::create_scene,
            .open = &open_scene,
            .draw_inspector = &scene_inspector,
        });
    }
} // namespace tau::editor::asset_editors
