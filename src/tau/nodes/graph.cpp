#include "tau/nodes/graph.h"

#include "tau/assets/texture.h"
#include "tau/components/reflect.h"
#include "tau/reflection.h"

#include <algorithm>

namespace tau::nodes
{
    type_e type_of(input_e type)
    {
        switch (type)
        {
        case input_e::WHOLE: return type_e::INT;
        case input_e::SWITCH: return type_e::BOOL;
        case input_e::VECTOR2: return type_e::FLOAT2;
        case input_e::VECTOR3: return type_e::FLOAT3;
        case input_e::COLOR: return type_e::FLOAT4;
        case input_e::TEXTURE: return type_e::TEXTURE;
        case input_e::CURVE: return type_e::CURVE;
        case input_e::GRADIENT: return type_e::GRADIENT;
        default: return type_e::FLOAT;
        }
    }

    value_t::field_e field_of(input_e type)
    {
        switch (type)
        {
        case input_e::TEXTURE: return value_t::TEXTURE;
        case input_e::CURVE: return value_t::CURVE;
        case input_e::GRADIENT: return value_t::GRADIENT;
        default: return value_t::NUMBER;
        }
    }

    const value_t* find(const std::vector<value_t>& values, std::string_view name)
    {
        const auto it = std::ranges::find_if(values, [name](const value_t& v) { return v.input == name; });
        return it != values.end() ? &*it : nullptr;
    }

    const value_t* find(const std::vector<value_t>& values, const input_t& input)
    {
        const value_t* found = find(values, input.name);
        for (size_t i = 0; !found && i < input.former.size(); i++) { found = find(values, input.former[i]); }
        return found;
    }

    const input_t* input_of(std::span<const input_t> inputs, std::string_view name)
    {
        const auto now = std::ranges::find(inputs, name, &input_t::name);
        if (now != inputs.end()) { return &*now; }
        const auto once = std::ranges::find_if(inputs, [name](const input_t& i)
                                               { return std::ranges::find(i.former, name) != i.former.end(); });
        return once != inputs.end() ? &*once : nullptr;
    }

    void set(std::vector<value_t>& values, value_t value)
    {
        const auto it = std::ranges::find(values, value.input, &value_t::input);
        if (it != values.end()) { *it = std::move(value); }
        else
        {
            values.push_back(std::move(value));
        }
    }
} // namespace tau::nodes

namespace tau::reflection
{
    namespace
    {
        using nodes::input_e;
        using nodes::input_t;

        bool is_number(const input_t& i) { return i.type <= input_e::VECTOR3; }
        bool has_numbers(const input_t& i) { return i.type <= input_e::COLOR; }
        bool is_texture(const input_t& i) { return i.type == input_e::TEXTURE; }
        bool is_curve(const input_t& i) { return i.type == input_e::CURVE; }
        bool is_gradient(const input_t& i) { return i.type == input_e::GRADIENT; }
    } // namespace

    void reflect_nodes(types_t& types)
    {
        // in value_t::field_e's order
        structure<nodes::value_t>(types, label("Value"))
            .partial<&nodes::value_t::set>()
            .field<&nodes::value_t::input>()
            .field<&nodes::value_t::number>()
            .field<&nodes::value_t::texture>()
            .field<&nodes::value_t::curve>()
            .field<&nodes::value_t::gradient>();
        structure<nodes::node_t>(types, label("Node"))
            .field<&nodes::node_t::id>(read_only)
            .field<&nodes::node_t::type>()
            .field<&nodes::node_t::at>(hidden)
            .field<&nodes::node_t::folded>(hidden)
            .field<&nodes::node_t::values>();
        structure<nodes::link_t>(types, label("Link"))
            .field<&nodes::link_t::from>()
            .field<&nodes::link_t::output>()
            .field<&nodes::link_t::to>()
            .field<&nodes::link_t::input>();
        structure<nodes::group_t>(types, label("Group"))
            .field<&nodes::group_t::id>(hidden)
            .field<&nodes::group_t::name>()
            .field<&nodes::group_t::comment>()
            .field<&nodes::group_t::tint>(label("Colour"))
            .field<&nodes::group_t::nodes>(hidden);
        structure<nodes::input_t>(types, label("Exposed Value"))
            .field<&nodes::input_t::id>(read_only)
            .field<&nodes::input_t::at>(hidden)
            .field<&nodes::input_t::name>(tooltip("What sources and the game know it by"))
            .field<&nodes::input_t::former>(hidden)
            .field<&nodes::input_t::tooltip>()
            .field<&nodes::input_t::type>()
            .field<&nodes::input_t::number>(visible_if<&has_numbers>, tooltip("Until a source sets it"))
            .field<&nodes::input_t::range>(visible_if<&is_number>,
                                           tooltip("Of its numbers in the Inspector. Both the same: any"))
            .field<&nodes::input_t::texture>(visible_if<&is_texture>)
            .field<&nodes::input_t::curve>(visible_if<&is_curve>)
            .field<&nodes::input_t::gradient>(visible_if<&is_gradient>);
    }
} // namespace tau::reflection
