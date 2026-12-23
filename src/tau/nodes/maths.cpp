#include "tau/nodes/maths.h"

#include "tau/nodes/program.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <string>

namespace tau::nodes::detail
{
    namespace
    {
        constexpr type_e ANY = type_e::ANY;
        constexpr type_e F1 = type_e::FLOAT;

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
            out.type = type;
            out.member.name = name;
            out.initial = {initial, initial, initial, initial};
            return out;
        }

        // F of every number, as wide as the node is
        template <auto F>
        void each(const call_t& c)
        {
            const auto of = [&](u32 input, u32 i) { return c.in[input].number[static_cast<i32>(i)]; };
            for (u32 i = 0; i < c.width; i++)
            {
                f32& out = c.out[0][static_cast<i32>(i)];
                if constexpr (requires { F(0.0f); }) { out = F(of(0, i)); }
                else if constexpr (requires { F(0.0f, 0.0f); }) { out = F(of(0, i), of(1, i)); }
                else if constexpr (requires { F(0.0f, 0.0f, 0.0f); }) { out = F(of(0, i), of(1, i), of(2, i)); }
                else
                {
                    out = F(of(0, i), of(1, i), of(2, i), of(3, i), of(4, i));
                }
            }
        }

        // as the GPU's, a NaN is 0
        f32 saturate(f32 x) { return x > 0.0f ? std::min(x, 1.0f) : 0.0f; }
        f32 mix(f32 a, f32 b, f32 t) { return a + (b - a) * t; }

        f32 dot_of(const call_t& c, const vec4& a, const vec4& b)
        {
            f32 sum = 0.0f;
            for (i32 i = 0; i < static_cast<i32>(c.width); i++) { sum += a[i] * b[i]; }
            return sum;
        }

        f32 length_of(const call_t& c) { return std::sqrt(dot_of(c, c.in[0].number, c.in[0].number)); }

        void add(std::vector<def_t>& out, const char* name, const char* label, const char* tooltip,
                 std::initializer_list<input_t> inputs, std::initializer_list<output_t> outputs, evaluate_fn_t evaluate)
        {
            def_t& d = out.emplace_back();
            d.type = std::string(MATH_MODULE) + "." + name;
            d.group = "Maths";
            d.label = label;
            d.tooltip = tooltip;
            d.evaluate = evaluate;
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
        std::vector<def_t> out;
        add(out, "add", "Add", "", {{"a"}, {"b"}}, {{"{0} + {1}"}}, &each<[](f32 a, f32 b) { return a + b; }>);
        add(out, "subtract", "Subtract", "", {{"a"}, {"b"}}, {{"{0} - {1}"}},
            &each<[](f32 a, f32 b) { return a - b; }>);
        add(out, "multiply", "Multiply", "",
            {
                {"a", 1.0f},
                {"b", 1.0f}
        },
            {{"{0} * {1}"}}, &each<[](f32 a, f32 b) { return a * b; }>);
        add(out, "divide", "Divide", "",
            {
                {"a", 1.0f},
                {"b", 1.0f}
        },
            {{"{0} / {1}"}}, &each<[](f32 a, f32 b) { return a / b; }>);
        add(out, "min", "Smaller", "The smaller of the two", {{"a"}, {"b"}}, {{"min({0}, {1})"}},
            &each<[](f32 a, f32 b) { return std::fmin(a, b); }>);
        add(out, "max", "Larger", "The larger of the two", {{"a"}, {"b"}}, {{"max({0}, {1})"}},
            &each<[](f32 a, f32 b) { return std::fmax(a, b); }>);
        add(out, "clamp", "Clamp", "Kept between the two",
            {
                {"value"},
                {"least"},
                {"most", 1.0f}
        },
            {{"clamp({0}, {1}, {2})"}}, &each<[](f32 v, f32 a, f32 b) { return std::fmin(std::fmax(v, a), b); }>);
        add(out, "lerp", "Mix", "a at 0, b at 1",
            {
                {"a"},
                {"b", 1.0f},
                {"share", 0.5f, F1}
        },
            {{"lerp({0}, {1}, {2})"}},
            [](const call_t& c) { c.out[0] = c.in[0].number + (c.in[1].number - c.in[0].number) * c.in[2].number.x; });
        add(out, "remap", "Remap", "From one range to another one, kept inside it",
            {
                {"value"},
                {"from_least"},
                {"from_most", 1.0f},
                {"to_least"},
                {"to_most", 1.0f}
        },
            {{"lerp({3}, {4}, saturate(({0} - {1}) / ({2} - {1})))"}},
            &each<[](f32 v, f32 a, f32 b, f32 to_a, f32 to_b)
                  { return mix(to_a, to_b, saturate((v - a) / (b - a))); }>);
        add(out, "smoothstep", "Smooth Step", "0 below the first, 1 above the second, smooth between them",
            {
                {"value"},
                {"least"},
                {"most", 1.0f}
        },
            {{"smoothstep({1}, {2}, {0})"}},
            &each<[](f32 v, f32 a, f32 b)
                  {
                      const f32 t = saturate((v - a) / (b - a));
                      return t * t * (3.0f - 2.0f * t);
                  }>);
        add(out, "one_minus", "One Minus", "", {{"value"}}, {{"1.0f - {0}"}}, &each<[](f32 v) { return 1.0f - v; }>);
        add(out, "abs", "Absolute", "", {{"value"}}, {{"abs({0})"}}, &each<[](f32 v) { return std::abs(v); }>);
        add(out, "floor", "Round Down", "", {{"value"}}, {{"floor({0})"}}, &each<[](f32 v) { return std::floor(v); }>);
        add(out, "fraction", "Fraction", "What is left above the whole number", {{"value"}}, {{"frac({0})"}},
            &each<[](f32 v) { return v - std::floor(v); }>);
        add(out, "power", "Power", "Of a value from 0 on",
            {
                {"value",    1.0f},
                {"exponent", 2.0f}
        },
            {{"pow(max({0}, 0.0f), {1})"}}, &each<[](f32 v, f32 e) { return std::pow(std::fmax(v, 0.0f), e); }>);
        add(out, "root", "Square Root", "",
            {
                {"value", 1.0f}
        },
            {{"sqrt(max({0}, 0.0f))"}}, &each<[](f32 v) { return std::sqrt(std::fmax(v, 0.0f)); }>);
        add(out, "sine", "Sine", "Of an angle in degrees", {{"degrees"}}, {{"sin(radians({0}))"}},
            &each<[](f32 v) { return std::sin(radians(v)); }>);
        add(out, "cosine", "Cosine", "Of an angle in degrees", {{"degrees"}}, {{"cos(radians({0}))"}},
            &each<[](f32 v) { return std::cos(radians(v)); }>);
        add(out, "length", "Length", "",
            {
                {"value"}
        },
            {{"length({0})", F1}}, [](const call_t& c) { c.out[0].x = length_of(c); });
        add(out, "normalize", "Direction", "One long; 0 stays 0", {{"value"}}, {{"{0} / max(length({0}), 1e-6f)"}},
            [](const call_t& c) { c.out[0] = c.in[0].number * (1.0f / std::max(length_of(c), 1e-6f)); });
        add(out, "dot", "Dot", "",
            {
                {"a"},
                {"b"}
        },
            {{"dot({0}, {1})", F1}}, [](const call_t& c) { c.out[0].x = dot_of(c, c.in[0].number, c.in[1].number); });
        add(out, "cross", "Cross", "",
            {
                {"a", 0.0f, type_e::FLOAT3},
                {"b", 0.0f, type_e::FLOAT3}
        },
            {{"cross({0}, {1})", type_e::FLOAT3}},
            [](const call_t& c) { c.out[0] = {cross(c.in[0].number.xyz(), c.in[1].number.xyz()), 0.0f}; });
        add(out, "combine", "Combine", "Numbers into a vector or a colour",
            {
                {"x", 0.0f, F1},
                {"y", 0.0f, F1},
                {"z", 0.0f, F1},
                {"w", 1.0f, F1}
        },
            {{"float4({0}, {1}, {2}, {3})", type_e::FLOAT4},
             {"float3({0}, {1}, {2})", type_e::FLOAT3, "xyz"},
             {"float2({0}, {1})", type_e::FLOAT2, "xy"}},
            [](const call_t& c)
            {
                c.out[0] = {c.in[0].number.x, c.in[1].number.x, c.in[2].number.x, c.in[3].number.x};
                c.out[1] = c.out[0];
                c.out[2] = c.out[0];
            });
        add(out, "split", "Split", "A vector or a colour into its numbers",
            {
                {"value", 0.0f, type_e::FLOAT4}
        },
            {{"{0}.x", F1, "x"}, {"{0}.y", F1, "y"}, {"{0}.z", F1, "z"}, {"{0}.w", F1, "w"}},
            [](const call_t& c)
            {
                for (i32 i = 0; i < 4; i++) { c.out[i].x = c.in[0].number[i]; }
            });
        add(out, "curve", "Curve", "The curve's value there",
            {
                {"at",    0.0f, F1           },
                {"curve", 0.0f, type_e::CURVE}
        },
            {{"{1}.at({0})", F1}},
            [](const call_t& c) { c.out[0].x = c.in[1].curve ? c.in[1].curve->at(c.in[0].number.x) : 1.0f; });
        add(out, "gradient", "Gradient", "The gradient's colour there",
            {
                {"at",       0.0f, F1              },
                {"gradient", 0.0f, type_e::GRADIENT}
        },
            {{"{1}.at({0})", type_e::FLOAT4}}, [](const call_t& c)
            { c.out[0] = c.in[1].gradient ? c.in[1].gradient->at(c.in[0].number.x) : vec4{1.0f, 1.0f, 1.0f, 1.0f}; });
        return out;
    }
} // namespace tau::nodes::detail
