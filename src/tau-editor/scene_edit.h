#pragma once

#include "tau/ecs_fwd.h"

#include <string>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the entity commands (create, duplicate, delete, frame, deselect, the prefab instance ones) and their helpers
namespace tau::editor::scene_edit
{
    void init(editor_context_t& ctx);

    std::string display_name(const world_t& world, ecs::entity_t entity);
    void append_subtree(const world_t& world, ecs::entity_t root, std::vector<ecs::entity_t>& out);
    // the selected entities without a selected ancestor, in tree order, then the transform-less; never the open
    // prefab's root
    std::vector<ecs::entity_t> selected_roots(world_t& world, const editor_context_t& ctx);
    // "Delete Cube", "Delete 3 Entities"
    std::string count_label(const char* verb, const world_t& world, const std::vector<ecs::entity_t>& entities);
} // namespace tau::editor::scene_edit
