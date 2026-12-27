#include "scene_edit.h"

#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/handles.h"
#include "tau-editor/history.h"
#include "tau-editor/panels/hierarchy.h"
#include "tau-editor/placing.h"
#include "tau-editor/prefab_edit.h"
#include "tau-editor/prefab_stage.h"
#include "tau-editor/scene_view.h"
#include "tau/asset.h"
#include "tau/components/tag.h"
#include "tau/components/transform.h"
#include "tau/engine.h"
#include "tau/entity.h"
#include "tau/guid.h"
#include "tau/prefab.h"
#include "tau/serialization.h"
#include "tau/systems/guid.h"
#include "tau/systems/transform.h"
#include "tau/world.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tau::editor::scene_edit
{
    namespace
    {
        using commands::command_e;
        using commands::request_t;

        // by the sibling indices down their paths; each parent on a path has its children walked once
        void sort_tree_order(const ecs::registry_t& reg, std::vector<ecs::entity_t>& entities)
        {
            if (entities.size() < 2) { return; }

            // null: the top level
            std::unordered_set<ecs::entity_t> parents;
            std::unordered_set<ecs::entity_t> on_path;
            for (const ecs::entity_t entity : entities)
            {
                for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY; e = transform_system::parent(reg, e))
                {
                    on_path.insert(e);
                    // its ancestors are in from the first time
                    if (!parents.insert(transform_system::parent(reg, e)).second) { break; }
                }
            }

            std::unordered_map<ecs::entity_t, u32> index;
            for (const ecs::entity_t parent : parents)
            {
                u32 i = 0;
                for (ecs::entity_t c = parent != ecs::NULL_ENTITY ? transform_system::first_child(reg, parent)
                                                                  : transform_system::first_root(reg);
                     c != ecs::NULL_ENTITY; c = transform_system::next_sibling(reg, c), i++)
                {
                    if (on_path.contains(c)) { index.emplace(c, i); }
                }
            }

            std::vector<std::pair<std::vector<u32>, ecs::entity_t>> keyed;
            keyed.reserve(entities.size());
            for (const ecs::entity_t entity : entities)
            {
                std::vector<u32> key;
                for (ecs::entity_t e = entity; e != ecs::NULL_ENTITY; e = transform_system::parent(reg, e))
                {
                    key.push_back(index.at(e));
                }
                std::reverse(key.begin(), key.end());
                keyed.emplace_back(std::move(key), entity);
            }
            std::sort(keyed.begin(), keyed.end());
            for (size_t i = 0; i < keyed.size(); i++) { entities[i] = keyed[i].second; }
        }

        ecs::entity_t primary(const world_t& world, const editor_context_t& ctx)
        { return guid_system::find(world.registry, ctx.selection.primary()); }

        bool editing(const editor_context_t& ctx) { return ctx.mode == editor_mode_e::EDIT; }

        bool has_selection(const editor_context_t& ctx)
        { return !ctx.selection.empty() && !handles::dragging() && !placing::active(); }

        // the request's instance root, else the primary selection's
        ecs::entity_t instance_of(world_t& world, const editor_context_t& ctx, u64 guid)
        {
            const ecs::entity_t entity = guid != 0 ? guid_system::find(world.registry, guid) : primary(world, ctx);
            return entity != ecs::NULL_ENTITY ? prefab_edit::instance_root(world, entity) : ecs::NULL_ENTITY;
        }

        bool can_edit_instance(const editor_context_t& ctx)
        { return editing(ctx) && instance_of(engine::get_active_world(), ctx, 0) != ecs::NULL_ENTITY; }

        // a model's prefab is read-only, an instance inside the open prefab applies through the stage
        bool can_apply(const editor_context_t& ctx)
        {
            if (!can_edit_instance(ctx) || prefab_stage::is_open()) { return false; }
            world_t& world = engine::get_active_world();
            const std::string path = prefab_edit::prefab_path(world, instance_of(world, ctx, 0));
            return !path.empty() && !assets::split_sub_asset(path).has_value();
        }

        void create_entity(world_t& world, editor_context_t& ctx, u64 parent_guid)
        {
            ecs::entity_t parent = parent_guid != 0 ? guid_system::find(world.registry, parent_guid) : ecs::NULL_ENTITY;
            if (parent == ecs::NULL_ENTITY) { parent = prefab_stage::root(world); }

            const u64 guid = guid::generate();
            const history::target_t target = history::entity_target(guid);
            history::begin(world, "Create Entity", {&target, 1});

            const entity_ref_t entity = entity::create(world, "New Entity", guid);
            if (entity.other(parent).has<transform_t>()) { entity.set_parent(entity.other(parent)); }
            ctx.selection.set(guid);
            panels::reveal_selection();

            history::end(world);
        }

        // children go along, referrers are in the step for undo
        void delete_selection(world_t& world, editor_context_t& ctx)
        {
            const std::vector<ecs::entity_t> roots = selected_roots(world, ctx);
            if (roots.empty()) { return; }

            std::vector<ecs::entity_t> doomed;
            for (const ecs::entity_t root : roots) { append_subtree(world, root, doomed); }
            // an instance's parts without a transform go with its root: in the step too
            prefab::append_loose_parts(world, roots, doomed);

            std::vector<history::target_t> targets;
            for (const ecs::entity_t entity : doomed)
            {
                targets.push_back(history::entity_target(guid_system::ensure(world.registry, entity)));
            }
            for (const ecs::entity_t entity : serialization::find_referrers(world, doomed))
            {
                targets.push_back(history::entity_target(guid_system::ensure(world.registry, entity)));
            }

            history::begin(world, count_label("Delete", world, roots), targets);

            entity::destroy_now(world, roots);
            ctx.selection.clear();

            history::end(world);
        }

        void duplicate_selection(world_t& world, editor_context_t& ctx)
        {
            const std::vector<ecs::entity_t> roots = selected_roots(world, ctx);
            if (roots.empty()) { return; }
            const std::vector<u64> copies = begin_duplicate(world, roots, count_label("Duplicate", world, roots));
            ctx.selection.assign(copies);
            history::end(world);
        }
    } // namespace

    void init(editor_context_t&)
    {
        constexpr commands::scope_e SCENE = commands::scope_e::SCENE;

        commands::set(command_e::CREATE_ENTITY,
                      {.id = "create_entity",
                       .label = "Create Entity",
                       .enabled = [](const editor_context_t& ctx) { return ctx.project.loaded; },
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       { create_entity(world, ctx, request.guid); }});
        commands::set(command_e::DUPLICATE_ENTITIES, {.id = "duplicate",
                                                      .label = "Duplicate",
                                                      .keys = {ImGuiMod_Ctrl | ImGuiKey_D},
                                                      .scope = SCENE,
                                                      .enabled = &has_selection,
                                                      .run = [](world_t& world, editor_context_t& ctx, const request_t&)
                                                      { duplicate_selection(world, ctx); }});
        commands::set(command_e::DELETE_ENTITIES, {.id = "delete",
                                                   .label = "Delete",
                                                   .keys = {ImGuiKey_Delete},
                                                   .scope = SCENE,
                                                   .enabled = &has_selection,
                                                   .run = [](world_t& world, editor_context_t& ctx, const request_t&)
                                                   { delete_selection(world, ctx); }});
        commands::set(command_e::FRAME_SELECTION,
                      {.id = "frame_selection",
                       .label = "Frame Selection",
                       .keys = {ImGuiKey_F},
                       .scope = SCENE,
                       .enabled = [](const editor_context_t& ctx) { return !ctx.selection.empty(); },
                       .run =
                           [](world_t& world, editor_context_t& ctx, const request_t& request)
                       {
                           const ecs::entity_t entity = request.guid != 0
                                                            ? guid_system::find(world.registry, request.guid)
                                                            : primary(world, ctx);
                           if (entity != ecs::NULL_ENTITY)
                           {
                               editor_camera::frame(world, scene_view::get().camera, {&entity, 1});
                           }
                       }});
        commands::set(command_e::SELECT_ENTITY,
                      {.label = "Select",
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       {
                           if (guid_system::find(world.registry, request.guid) == ecs::NULL_ENTITY) { return; }
                           ctx.selection.set(request.guid);
                           panels::reveal_selection();
                       }});
        commands::set(command_e::DESELECT, {.id = "deselect",
                                            .label = "Deselect",
                                            .keys = {ImGuiKey_Escape},
                                            .scope = SCENE,
                                            .enabled = &has_selection,
                                            // a clicked point first
                                            .run = [](world_t&, editor_context_t& ctx, const request_t&)
                                            {
                                                if (!handles::drop_point()) { ctx.selection.clear(); }
                                            }});

        commands::set(command_e::REVERT_PREFAB,
                      {.id = "revert_prefab",
                       .label = "Revert Prefab",
                       .enabled = &can_edit_instance,
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       {
                           const ecs::entity_t root = instance_of(world, ctx, request.guid);
                           if (root != ecs::NULL_ENTITY) { prefab_edit::revert(world, root); }
                       }});
        commands::set(command_e::APPLY_PREFAB,
                      {.id = "apply_prefab",
                       .label = "Apply Prefab",
                       .enabled = &can_apply,
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       {
                           const ecs::entity_t root = instance_of(world, ctx, request.guid);
                           if (root != ecs::NULL_ENTITY) { prefab_edit::apply(world, root); }
                       }});
        commands::set(command_e::UNPACK_PREFAB,
                      {.id = "unpack_prefab",
                       .label = "Unpack Prefab",
                       .enabled = &can_edit_instance,
                       .run = [](world_t& world, editor_context_t& ctx, const request_t& request)
                       {
                           const ecs::entity_t root = instance_of(world, ctx, request.guid);
                           if (root != ecs::NULL_ENTITY) { prefab_edit::unpack(world, root); }
                       }});
    }

    std::string display_name(const world_t& world, ecs::entity_t entity)
    {
        const tag_t* tag = world.registry.try_get<tag_t>(entity);
        return tag ? tag->name : "Entity " + std::to_string(ecs::get_entity_id(entity));
    }

    void append_subtree(const world_t& world, ecs::entity_t root, std::vector<ecs::entity_t>& out)
    {
        out.push_back(root);
        for (ecs::entity_t child = transform_system::first_child(world.registry, root); child != ecs::NULL_ENTITY;
             child = transform_system::next_sibling(world.registry, child))
        {
            append_subtree(world, child, out);
        }
    }

    bool selected_above(const world_t& world, const editor_context_t& ctx, ecs::entity_t entity)
    {
        const ecs::registry_t& reg = world.registry;
        for (ecs::entity_t p = transform_system::parent(reg, entity); p != ecs::NULL_ENTITY;
             p = transform_system::parent(reg, p))
        {
            if (ctx.selection.contains(guid_system::of(reg, p))) { return true; }
        }
        return false;
    }

    std::vector<ecs::entity_t> selected_roots(world_t& world, const editor_context_t& ctx)
    {
        const ecs::registry_t& reg = world.registry;
        std::vector<ecs::entity_t> roots;
        std::vector<ecs::entity_t> flat;
        for (const u64 guid : ctx.selection.keys())
        {
            const ecs::entity_t entity = guid_system::find(reg, guid);
            if (entity == ecs::NULL_ENTITY) { continue; }
            if (!reg.all_of<transform_t>(entity)) { flat.push_back(entity); }
            else if (!selected_above(world, ctx, entity)) { roots.push_back(entity); }
        }

        sort_tree_order(reg, roots);
        std::sort(flat.begin(), flat.end());
        roots.insert(roots.end(), flat.begin(), flat.end());
        std::erase(roots, prefab_stage::root(world));
        return roots;
    }

    std::vector<u64> begin_duplicate(world_t& world, std::span<const ecs::entity_t> roots, std::string_view label)
    {
        std::vector<ecs::entity_t> entities;
        for (const ecs::entity_t root : roots) { append_subtree(world, root, entities); }
        prefab::append_loose_parts(world, roots, entities);

        std::unordered_map<u64, u64> new_guids;
        std::vector<history::target_t> targets;
        for (const ecs::entity_t entity : entities)
        {
            const u64 copy = guid::generate();
            new_guids.emplace(guid_system::ensure(world.registry, entity), copy);
            targets.push_back(history::entity_target(copy));
        }

        history::begin(world, label, targets);
        serialization::duplicate_entities(world, entities, new_guids);

        std::vector<u64> copies;
        for (const ecs::entity_t root : roots)
        {
            copies.push_back(new_guids.at(guid_system::of(world.registry, root)));
        }
        return copies;
    }

    std::string count_label(const char* verb, const world_t& world, const std::vector<ecs::entity_t>& entities)
    {
        if (entities.size() == 1) { return std::string(verb) + " " + display_name(world, entities.front()); }
        return std::string(verb) + " " + std::to_string(entities.size()) + " Entities";
    }
} // namespace tau::editor::scene_edit
