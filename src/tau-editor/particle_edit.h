#pragma once

#include "tau-editor/asset_cook.h"

#include <span>
#include <string_view>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// particle effects in Edit: the selected sources and those below selected entities play, on repeat; what is wrong with
// an effect's graphs is above its fields
namespace tau::editor::particle_edit
{
    void init(editor_context_t& ctx);
    // after the panels, before the world's update
    void update(world_t& world, editor_context_t& ctx);

    // what the compiler had against the graphs of a tree, in place of what it had before
    void cooked(std::string_view name_space, std::span<const asset_cook::graph_issue_t> issues);
} // namespace tau::editor::particle_edit
