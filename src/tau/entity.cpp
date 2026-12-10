#include "entity.h"

#include "tau/systems/transform.h"
#include "tau/world_internal.h"

namespace tau::entity
{
    void destroy(world_t& world, std::span<const ecs::entity_t> entities, const destroy_desc_t& desc)
    {
        std::vector<ecs::entity_t>& queue = world_access_t::doomed(world, desc.keep_children);
        queue.insert(queue.end(), entities.begin(), entities.end());
    }

    void destroy_now(world_t& world, std::span<const ecs::entity_t> entities, const destroy_desc_t& desc)
    {
        if (desc.keep_children)
        {
            for (const ecs::entity_t entity : entities) { transform_system::lift_children(world.registry, entity); }
        }
        transform_system::destroy(world.registry, entities);
    }
} // namespace tau::entity
