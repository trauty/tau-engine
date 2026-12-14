#pragma once

#include "tau/ecs_fwd.h"
#include "tau/math.h"

#include <span>

namespace tau::transform_system
{
    // the true pose, composed from the locals now: sees this stage's writes; the identity without a transform
    TAU_ENGINE_API mat4 world_matrix(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API vec3 world_position(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API quat world_rotation(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API vec3 world_scale(const ecs::registry_t& reg, ecs::entity_t entity);

    // the shown pose, what the frame draws: the last update's (interpolated bodies); one created since: the true pose
    TAU_ENGINE_API mat4 shown_world_matrix(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API vec3 shown_world_position(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API quat shown_world_rotation(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API vec3 shown_world_scale(const ecs::registry_t& reg, ecs::entity_t entity);

    // the locals change so the true pose becomes this
    TAU_ENGINE_API void set_world_position(ecs::registry_t& reg, ecs::entity_t entity, vec3 position);
    TAU_ENGINE_API void set_world_rotation(ecs::registry_t& reg, ecs::entity_t entity, quat rotation);
    TAU_ENGINE_API void set_world_pose(ecs::registry_t& reg, ecs::entity_t entity, vec3 position, quat rotation);

    // before: sibling to go in front of, null = last
    TAU_ENGINE_API void set_parent(ecs::registry_t& reg, ecs::entity_t child, ecs::entity_t parent,
                                   ecs::entity_t before = ecs::NULL_ENTITY);
    // keeps the true world pose, local values adjust
    TAU_ENGINE_API void set_parent_keep_world(ecs::registry_t& reg, ecs::entity_t child, ecs::entity_t parent,
                                              ecs::entity_t before = ecs::NULL_ENTITY);

    // the links, null without a transform
    TAU_ENGINE_API ecs::entity_t first_root(const ecs::registry_t& reg);
    TAU_ENGINE_API ecs::entity_t parent(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API ecs::entity_t first_child(const ecs::registry_t& reg, ecs::entity_t entity);
    TAU_ENGINE_API ecs::entity_t next_sibling(const ecs::registry_t& reg, ecs::entity_t entity);

    // the same for a loop over many entities: the hierarchy looked up once, each call reads the links as they are
    struct links_t
    {
        ecs::entity_t parent = ecs::NULL_ENTITY;
        ecs::entity_t first_child = ecs::NULL_ENTITY;
        ecs::entity_t next_sibling = ecs::NULL_ENTITY;
    };
    struct links_view_t
    { const void* hierarchy = nullptr; };
    TAU_ENGINE_API links_view_t links_view(const ecs::registry_t& reg);
    TAU_ENGINE_API links_t links(const links_view_t& view, ecs::entity_t entity);

    // changes with every link change at or below the entity (a child added, moved, reordered or removed), 0 without
    // a transform: data derived from a subtree rebuilds when it differs
    TAU_ENGINE_API u32 subtree_version(const ecs::registry_t& reg, ecs::entity_t entity);
    // changes with every link change anywhere, a new transform included
    TAU_ENGINE_API u32 version(const ecs::registry_t& reg);

    // the entities and everything below them now, as one batch: nothing moves up; repeats, invalid entities and
    // entities inside another one's subtree are fine. Removing a transform, or a plain reg.destroy, moves the
    // children up instead (Debug warns for the destroy)
    TAU_ENGINE_API void destroy(ecs::registry_t& reg, std::span<const ecs::entity_t> roots);
    // the children move up to its parent in its place, keeping their world pose
    TAU_ENGINE_API void lift_children(ecs::registry_t& reg, ecs::entity_t entity);
    // every entity of the registry; the hierarchy goes at once, without move-ups
    TAU_ENGINE_API void destroy_all(ecs::registry_t& reg);

    // entities whose shown world matrix changed in this frame's updates, valid until the next frame's first; one
    // moved again in LATE's pass is listed twice
    TAU_ENGINE_API std::span<const ecs::entity_t> changed(const ecs::registry_t& reg);

    void connect(ecs::registry_t& reg);
    // again: a second pass in the same frame, its changes added to the first's
    void update(ecs::registry_t& reg, bool again = false);
} // namespace tau::transform_system
