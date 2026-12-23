#pragma once

#include "tau/asset.h"
#include "tau/curve.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/nodes/types.h"
#include "tau/reflection.h"

#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tau { struct texture_t; }

// node graphs as data: nodes, the values of their inputs, links between them. What kinds of nodes there are is in the
// library (library.h), what a graph does is its owner's (particles/effect.h)
namespace tau::nodes
{
    // an input's value by its name, one of the fields as the input takes it: a node's nothing is linked to, or a
    // graph's own (input_t) as whoever uses the graph sets it
    struct value_t
    {
        // set's bits: the fields as they are reflected
        enum field_e : u32
        {
            INPUT,
            NUMBER,
            TEXTURE,
            CURVE,
            GRADIENT,
        };

        reflection::set_fields_t set;
        std::string input;
        // as many as it takes; a bool is 0 or 1
        vec4 number;
        asset_t<texture_t> texture;
        curve_t curve;
        gradient_t gradient;

        value_t() = default;
        value_t(std::string name, f32 x) : value_t(std::move(name), vec4{x, 0.0f, 0.0f, 0.0f}) {}
        value_t(std::string name, vec2 v) : value_t(std::move(name), vec4{v.x, v.y, 0.0f, 0.0f}) {}
        value_t(std::string name, vec3 v) : value_t(std::move(name), vec4{v, 1.0f}) {}
        value_t(std::string name, vec4 v) : value_t(std::move(name), NUMBER) { number = v; }
        value_t(std::string name, asset_t<texture_t> t) : value_t(std::move(name), TEXTURE) { texture = t; }
        value_t(std::string name, curve_t c) : value_t(std::move(name), CURVE) { curve = std::move(c); }
        value_t(std::string name, gradient_t g) : value_t(std::move(name), GRADIENT) { gradient = std::move(g); }

      private:
        value_t(std::string name, field_e field) : input(std::move(name))
        {
            set.add(INPUT);
            set.add(field);
        }
    };

    struct node_t
    {
        // its own in the graph, never 0
        u32 id = 0;
        // def_t::type: "particle_nodes.gravity", "math.add"
        std::string type;
        // on the canvas; folded: its title alone
        vec2 at;
        bool folded = false;
        // those that differ from the defaults
        std::vector<value_t> values;
    };

    // an output has any number of them, an input one
    struct link_t
    {
        // a node, or an input_t: its only output is RESULT
        u32 from = 0;
        std::string output;
        u32 to = 0;
        std::string input;
    };

    enum class input_e : u8
    {
        NUMBER,
        WHOLE,
        SWITCH,
        VECTOR2,
        VECTOR3,
        COLOR,
        TEXTURE,
        CURVE,
        GRADIENT,
    };
    TAU_ENGINE_API type_e type_of(input_e type);
    // where a value_t holds one
    TAU_ENGINE_API value_t::field_e field_of(input_e type);

    // a value the graph leaves to whoever uses it, known to them by its name: here what it is until they set it
    struct input_t
    {
        // unlike every node's
        u32 id = 0;
        vec2 at;
        std::string name;
        // names it had: values set and links made by those still reach it
        std::vector<std::string> former;
        std::string tooltip;
        input_e type = input_e::NUMBER;
        vec4 number;
        asset_t<texture_t> texture;
        curve_t curve;
        gradient_t gradient;
        // of its numbers in the editor, both the same: any
        vec2 range;
    };

    enum class tint_e : u8
    {
        NONE,
        GREEN,
        BLUE,
        VIOLET,
        ORANGE,
        RED,
    };

    // nodes in a frame of their own on the canvas; what they do stays the same
    struct group_t
    {
        // unlike every node's
        u32 id = 0;
        std::string name;
        std::string comment;
        tint_e tint = tint_e::NONE;
        // their ids, each in one group at most
        std::vector<u32> nodes;
    };

    // of a list by name, null: not in it
    TAU_ENGINE_API const value_t* find(const std::vector<value_t>& values, std::string_view name);
    // what is set over a graph's own value: by its name, else by a former one
    TAU_ENGINE_API const value_t* find(const std::vector<value_t>& values, const input_t& input);
    // one of a graph's own values by its name, else by a former one; null: none
    TAU_ENGINE_API const input_t* input_of(std::span<const input_t> inputs, std::string_view name);
    // into the list, in place of one of that name
    TAU_ENGINE_API void set(std::vector<value_t>& values, value_t value);
} // namespace tau::nodes
