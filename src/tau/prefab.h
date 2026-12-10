#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/entity.h"
#include "tau/math.h"

#include <optional>
#include <span>
#include <vector>

namespace tau
{
    struct prefab_t;
    struct world_t;

    // what a spawn's position and rotation are given in
    enum class space_e : u8_t
    {
        // the world; one left out is the parent's (no parent: the origin's)
        WORLD,
        // the parent's (no parent: the world); one left out is the identity
        LOCAL,
    };

    struct spawn_desc_t
    {
        // the root goes below it as its last child; none: a top-level entity
        ecs::entity_t parent = ecs::NULL_ENTITY;
        // where the prefab goes: its root's own pose is kept relative to it (an imported model's turn stays).
        // Neither given: the root keeps its own pose below the parent. No scale: set the root's local_scale
        std::optional<vec3> position;
        std::optional<quat> rotation;
        space_e space = space_e::WORLD;
        // false: the root starts turned off, so everything in it starts inactive
        bool enabled = true;
        // the root's guid (0 or taken: a new one); the parts' follow from it, so the same guid gives the same parts
        u64_t guid = 0;
    };
} // namespace tau

namespace tau::prefab
{
    // a new instance of the prefab, at once and safe inside a stage: it only adds entities and their components (each
    // straight into the pool its on / off state names). The prefab's flat data is decoded at its first spawn and kept
    // until the prefab changes (a reload, an edit in the editor). Invalid when the prefab is not loaded; the world's
    // thread only
    TAU_ENGINE_API entity_ref_t spawn(world_t& world, asset_t<prefab_t> prefab, const spawn_desc_t& desc = {});
    // that decode ahead of the first spawn (behind a load screen); false: the prefab is not loaded
    TAU_ENGINE_API bool prepare(world_t& world, asset_t<prefab_t> prefab);

    // an instance's parts without a transform sit outside its subtree: those of every instance whose root is in one of
    // the subtrees, appended to out (out may be the roots' own vector)
    TAU_ENGINE_API void append_loose_parts(const world_t& world, std::span<const ecs::entity_t> roots,
                                           std::vector<ecs::entity_t>& out);
} // namespace tau::prefab
