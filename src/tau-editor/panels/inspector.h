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
} // namespace tau::editor::panels