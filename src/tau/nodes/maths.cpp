#include "tau/nodes/maths.h"

#include <initializer_list>
#include <string>

namespace tau::nodes::detail
{
    namespace
    {
        using type_e = shader_member_type_e;
        // as wide as the widest linked to the node
        constexpr type_e ANY = type_e::UNKNOWN;

        struct input_t
        {
            const char* name;
            f32 initial = 0.0f;
            type_e type = ANY;
        };

        struct output_t
        {
            const char* code;
            type_e type = ANY;
            const char* name = RESULT.data();
        };

        pin_t pin(const char* name, type_e type, f32 initial)
        {
            pin_t out;
            out.member.name = name;
            out.member.type = type;
            out.initial = {initial, initial, initial, initial};
            return out;
        }

        void add(std::vector<def_t>& out, const char* name, const char* label, const char* tooltip,
                 std::initializer_list<input_t> inputs, std::initializer_list<output_t> outputs)
        {
            def_t& d = out.emplace_back();
            d.type = std::string(MATH_MODULE) + "." + name;
            d.group = "Maths";
            d.label = label;
            d.tooltip = tooltip;
            for (const input_t& i : inputs) { d.inputs.push_back(pin(i.name, i.type, i.initial)); }
            for (const output_t& o : outputs)
            {
                d.outputs.push_back(pin(o.name, o.type, 0.0f));
                d.code.emplace_back(o.code);
            }
        }
    } // namespace

    std::vector<def_t> maths()
    {
        constexpr type_e F1 = type_e::FLOAT;
        std::vector<def_t> out;
        add(out, "add", "Add", "", {{"a"}, {"b"}}, {{"{0} + {1}"}});
        add(out, "subtract", "Subtract", "", {{"a"}, {"b"}}, {{"{0} - {1}"}});
        add(out, "multiply", "Multiply", "",
            {
                {"a", 1.0f},
                {"b", 1.0f}
        },
            {{"{0} * {1}"}});
        add(out, "divide", "Divide", "",
            {
                {"a", 1.0f},
                {"b", 1.0f}
        },
            {{"{0} / {1}"}});
        add(out, "min", "Smaller", "The smaller of the two", {{"a"}, {"b"}}, {{"min({0}, {1})"}});
        add(out, "max", "Larger", "The larger of the two", {{"a"}, {"b"}}, {{"max({0}, {1})"}});
        add(out, "clamp", "Clamp", "Kept between the two",
            {
                {"value"},
                {"least"},
                {"most", 1.0f}
        },
            {{"clamp({0}, {1}, {2})"}});
        add(out, "lerp", "Mix", "a at 0, b at 1",
            {
                {"a"},
                {"b", 1.0f},
                {"share", 0.5f, F1}
        },
            {{"lerp({0}, {1}, {2})"}});
        add(out, "remap", "Remap", "From one range to another one, kept inside it",
            {
                {"value"},
                {"from_least"},
                {"from_most", 1.0f},
                {"to_least"},
                {"to_most", 1.0f}
        },
            {{"lerp({3}, {4}, saturate(({0} - {1}) / ({2} - {1})))"}});
        add(out, "smoothstep", "Smooth Step", "0 below the first, 1 above the second, smooth between them",
            {
                {"value"},
                {"least"},
                {"most", 1.0f}
        },
            {{"smoothstep({1}, {2}, {0})"}});
        add(out, "one_minus", "One Minus", "", {{"value"}}, {{"1.0f - {0}"}});
        add(out, "abs", "Absolute", "", {{"value"}}, {{"abs({0})"}});
        add(out, "floor", "Round Down", "", {{"value"}}, {{"floor({0})"}});
        add(out, "fraction", "Fraction", "What is left above the whole number", {{"value"}}, {{"frac({0})"}});
        add(out, "power", "Power", "Of a value from 0 on",
            {
                {"value",    1.0f},
                {"exponent", 2.0f}
        },
            {{"pow(max({0}, 0.0f), {1})"}});
        add(out, "root", "Square Root", "",
            {
                {"value", 1.0f}
        },
            {{"sqrt(max({0}, 0.0f))"}});
        add(out, "sine", "Sine", "Of an angle in degrees", {{"degrees"}}, {{"sin(radians({0}))"}});
        add(out, "cosine", "Cosine", "Of an angle in degrees", {{"degrees"}}, {{"cos(radians({0}))"}});
        add(out, "length", "Length", "",
            {
                {"value"}
        },
            {{"length({0})", F1}});
        add(out, "normalize", "Direction", "One long; 0 stays 0", {{"value"}}, {{"{0} / max(length({0}), 1e-6f)"}});
        add(out, "dot", "Dot", "",
            {
                {"a"},
                {"b"}
        },
            {{"dot({0}, {1})", F1}});
        add(out, "cross", "Cross", "",
            {
                {"a", 0.0f, type_e::FLOAT3},
                {"b", 0.0f, type_e::FLOAT3}
        },
            {{"cross({0}, {1})", type_e::FLOAT3}});
        add(out, "combine", "Combine", "Numbers into a vector or a colour",
            {
                {"x", 0.0f, F1},
                {"y", 0.0f, F1},
                {"z", 0.0f, F1},
                {"w", 1.0f, F1}
        },
            {{"float4({0}, {1}, {2}, {3})", type_e::FLOAT4},
             {"float3({0}, {1}, {2})", type_e::FLOAT3, "xyz"},
             {"float2({0}, {1})", type_e::FLOAT2, "xy"}});
        add(out, "split", "Split", "A vector or a colour into its numbers",
            {
                {"value", 0.0f, type_e::FLOAT4}
        },
            {{"{0}.x", F1, "x"}, {"{0}.y", F1, "y"}, {"{0}.z", F1, "z"}, {"{0}.w", F1, "w"}});
        return out;
    }
} // namespace tau::nodes::detail
