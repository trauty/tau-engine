#include "entity.h"

#include "tau/particles/particles_internal.h"
#include "tau/physics/physics_internal.h"
#include "tau/prefab.h"
#include "tau/render/scene.h"
#include "tau/systems/enabled.h"
#include "tau/systems/force_field.h"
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
            transform_system::destroy(world.registry, entities);
            return;
        }

        // an instance's parts without a transform go with its root
        std::vector<ecs::entity_t> loose;
        prefab::append_loose_parts(world, entities, loose);
        if (loose.empty())
        {
            transform_system::destroy(world.registry, entities);
            return;
        }
        loose.insert(loose.end(), entities.begin(), entities.end());
        transform_system::destroy(world.registry, loose);
    }

    void teleport(world_t& world, ecs::entity_t entity)
    {
        particles::detail::teleport(world, entity);
        force_field_system::teleport(world.registry, entity);
        renderer::scene::teleport(world, entity);
    }

    void teleport(world_t& world, ecs::entity_t entity, const mat4& carry)
    {
        physics::detail::carry(world, entity, carry);
        particles::detail::teleport(world, entity);
        force_field_system::teleport(world.registry, entity);
        renderer::scene::teleport(world, entity, carry);
    }

    void set_enabled(world_t& world, std::span<const ecs::entity_t> entities, bool enabled)
    { enabled_system::request(world, entities, 0, enabled); }

    void set_enabled_now(world_t& world, std::span<const ecs::entity_t> entities, bool enabled)
    { enabled_system::set_enabled_now(world, entities, enabled); }
} // namespace tau::entity
