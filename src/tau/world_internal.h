#pragma once

#include "tau/world.h"

#include <utility>
#include <vector>

namespace tau
{
    // the engine's way to a world's internals; game code has no use for it
    struct world_access_t
    {
        static physics::detail::state_t*& physics_state(world_t& world) { return world.physics_state; }
        static physics::detail::state_t* physics_state(const world_t& world) { return world.physics_state; }
        static particles::detail::state_t*& particles(world_t& world) { return world.particles_state; }
        static particles::detail::state_t* particles(const world_t& world) { return world.particles_state; }
        static scene::detail::state_t*& scene_state(world_t& world) { return world.scene_state; }
        static scene::detail::state_t* scene_state(const world_t& world) { return world.scene_state; }
        static co::detail::scheduler_t*& coroutines(world_t& world) { return world.coroutines; }
        static co::detail::scheduler_t* coroutines(const world_t& world) { return world.coroutines; }
        static renderer::render_scene_t*& render_scene(world_t& world) { return world.render_scene; }
        static renderer::render_scene_t* render_scene(const world_t& world) { return world.render_scene; }
        static content_e take_pending_content(world_t& world)
        { return std::exchange(world.pending_content, content_e::NONE); }
        static bool in_fixed_step(const world_t& world) { return world.in_fixed_step; }
        static std::vector<ecs::entity_t>& doomed(world_t& world, bool keep_children)
        { return keep_children ? world.doomed_lifting : world.doomed; }
    };
} // namespace tau
