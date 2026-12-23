#pragma once

#include "tau-editor/editor_context.h"
#include "tau/reflection.h"
#include "tau/world.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau::editor::panels
{
    void draw_inspector(world_t& world, editor_context_t& ctx);
    // a struct's fields, edited in place; skip: field names left out
    bool draw_fields(world_t& world, reflection::ref_t value, std::span<const std::string_view> skip = {});
    bool draw_field(world_t& world, reflection::ref_t object, const reflection::field_t& field);

    // a list of assets drawn as named slots: the owning struct's value in, one label per slot out
    using slot_labels_fn_t = std::vector<std::string> (*)(reflection::cref_t instance);
    void add_slot_labels(u32 type_id, u32 field_id, slot_labels_fn_t labels);

    // a field or every value of a type drawn by its own widget; the drawer's true: it changed
    using field_drawer_fn_t = bool (*)(world_t& world, reflection::ref_t object, const reflection::field_t& field);
    void add_field_drawer(u32 type_id, u32 field_id, field_drawer_fn_t draw);
    using type_drawer_fn_t = bool (*)(world_t& world, const char* label, void* value);
    void add_type_drawer(u32 type_id, type_drawer_fn_t draw);
    // left of the next row: set here, not the default
    void mark_override();

    // a component's warnings below its fields (what keeps it from working), one line each; none: works
    using notes_fn_t = std::vector<std::string> (*)(world_t& world, ecs::entity_t entity);
    void add_component_notes(u32 type_id, notes_fn_t notes);

    // what a component that is on can do, below its fields and notes: buttons, its state in Play
    using footer_fn_t = void (*)(world_t& world, editor_context_t& ctx, ecs::entity_t entity);
    void add_component_footer(u32 type_id, footer_fn_t draw);
} // namespace tau::editor::panels