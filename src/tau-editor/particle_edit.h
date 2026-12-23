#pragma once

#include "tau-editor/asset_cook.h"
#include "tau/asset.h"
#include "tau/nodes/program.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
    struct particle_effect_t;
    struct particle_emitter_t;
} // namespace tau

// particle effects in Edit: the selected sources, those below selected entities and those of the open graph or the
// inspected effect play, on repeat; what is wrong with an effect's graphs; a changed graph's code is built while the
// effect is not saved yet
namespace tau::editor::particle_edit
{
    void init(editor_context_t& ctx);
    // after the panels, before the world's update
    void update(world_t& world, editor_context_t& ctx);

    // what is wrong with an effect's graphs, by the node at fault
    std::vector<nodes::issue_t> issues_of(const particle_effect_t& effect);
    // with what the last cooks had against it, kept while it stays as it is
    const std::vector<nodes::issue_t>& check(asset_handle_t handle, const particle_effect_t& effect);
    // the same, a line each with the node's place
    std::vector<std::string> notes(asset_handle_t handle, const particle_effect_t& effect);

    // of a step of Start Others: "Sparks > On Hit"
    std::string starter_name(const particle_effect_t& effect, u32 step);
    // fields of an emitter that count for nothing by what starts it, those a link sets apart
    std::vector<std::string_view> unused_fields(const particle_effect_t& effect, const particle_emitter_t& emitter);
    // "512 alive", and the room for those that particles start
    std::string alive_text(const world_t& world);

    // the code of a changed graph is not there yet: a cook will bring it, or has something against it
    bool is_building();
    // the effects with unsaved edits, for a cook
    std::vector<asset_cook::unsaved_t> unsaved();

    // what the compiler had against the graphs of a tree, in place of what it had before
    void cooked(std::string_view name_space, std::span<const asset_cook::graph_issue_t> issues);
} // namespace tau::editor::particle_edit
