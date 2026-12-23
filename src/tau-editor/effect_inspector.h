#pragma once

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/nodes/graph.h"

#include <functional>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
    struct particle_effect_t;
} // namespace tau

// a particle effect in the Inspector: what is selected in its open graph with all its values, else the effect's own
// settings without its nodes
namespace tau::editor::effect_inspector
{
    void draw(world_t& world, editor_context_t& ctx, asset_handle_t handle);
    // each frame after the panels
    void update(world_t& world);

    // an effect's exposed values as set over its own, by a source or an effect around it. linked: draws the value of
    // one that a link sets, false: none does. True: changed
    bool draw_values(world_t& world, data_ref_t<particle_effect_t> of, std::vector<nodes::value_t>& values,
                     const std::function<bool(const nodes::input_t&)>& linked = {});
} // namespace tau::editor::effect_inspector
