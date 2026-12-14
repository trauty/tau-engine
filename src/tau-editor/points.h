#pragma once

#include "tau/defines.h"
#include "tau/ecs_fwd.h"
#include "tau/math.h"

#include <optional>
#include <string>
#include <vector>

namespace tau
{
    struct world_t;
    namespace reflection { enum class point_space_e : u8; }
} // namespace tau

// component fields reflected with point(): read and written as world positions
namespace tau::editor::points
{
    // by hashes: survives reflection builds
    struct id_t
    {
        u64 entity = 0;
        u32 type = 0;
        // the leaf's path in its component
        u32 path = 0;

        bool operator==(const id_t&) const = default;
    };

    struct point_t
    {
        id_t id;
        vec3 world;
        // unit axes of the point's space
        vec3 axes[3];
    };

    // in component and declaration order; hidden and invisible fields left out
    void collect(ecs::registry_t& reg, ecs::entity_t entity, std::vector<point_t>& out);
    std::optional<point_t> find(ecs::registry_t& reg, const id_t& id);
    // its field's label, empty when gone
    std::string label(const id_t& id);
    // the field set, then its component's on_changed
    bool set_world(world_t& world, const id_t& id, vec3 position);

    // the point's space for the entity
    mat4 space_matrix(const ecs::registry_t& reg, ecs::entity_t entity, reflection::point_space_e space);
} // namespace tau::editor::points
