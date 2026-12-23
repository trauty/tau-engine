#pragma once

#include "tau/asset.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/reflection.h"

#include <string>
#include <vector>

namespace tau { struct texture_t; }

// node graphs as data: nodes, the values of their inputs, links between them. What kinds of nodes there are is in the
// library (library.h), what a graph does is its owner's (particles/effect.h)
namespace tau::nodes
{
    // an input nothing is linked to
    struct value_t
    {
        reflection::set_fields_t set;
        std::string input;
        // as many as it takes; a bool is 0 or 1
        vec4 number;
        asset_t<texture_t> texture;
    };

    struct node_t
    {
        // its own in the graph, never 0
        u32 id = 0;
        // def_t::type: "particle_nodes.gravity", "math.add"
        std::string type;
        // on the canvas
        vec2 at;
        // those that differ from the defaults
        std::vector<value_t> values;
    };

    // an output has any number of them, an input one
    struct link_t
    {
        u32 from = 0;
        std::string output;
        u32 to = 0;
        std::string input;
    };
} // namespace tau::nodes
