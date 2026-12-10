#pragma once

#include "tau/scene.h"

#include <span>
#include <string_view>

namespace tau
{
    // a root's scene when it is not the active one (untagged: the active scene); children follow their root. Engine
    // only, never saved
    struct scene_member_t
    { scene_id_t scene = scene_id_t::NONE; };
} // namespace tau

namespace tau::scene::detail
{
    struct state_t;

    void create(world_t& world);
    void destroy(world_t& world);

    // the frame's start: finished decodes, loads whose assets are in commit, their hooks
    void update(world_t& world);
    // the pending loads at once: waits for their jobs and assets, then commits (a startup scene); false: one failed
    // or the time ran out
    TAU_ENGINE_API bool complete(world_t& world, u32_t timeout_ms);
    // world.clear(): loads stop, every scene goes, a new active scene; no hooks
    void reset(world_t& world);
    // LOADED for the scenes there / UNLOADING for those still there
    void begin_play(world_t& world);
    void end_play(world_t& world);

    // the active scene's path, after the editor opened a file into it
    TAU_ENGINE_API void set_path(world_t& world, scene_id_t scene, std::string_view path);
    // a single load came in since the last reset (the editor's Stop announces a LOAD)
    TAU_ENGINE_API bool switched(const world_t& world);

    // the entities without a parent among them into the scene
    void assign(world_t& world, std::span<const ecs::entity_t> entities, scene_id_t scene);

    // the transform system's: a child whose transform went keeps its root's scene, tagged at the next scene step (its
    // own destroy may be under way)
    void defer_member(ecs::registry_t& reg, ecs::entity_t entity, scene_id_t scene);
} // namespace tau::scene::detail
