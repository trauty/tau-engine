#include "tau/math.h"
#include "tau/nodes/maths.h"
#include "tau/nodes/program.h"

#include <initializer_list>
#include <string>

// values only the CPU knows, the same for all particles of a frame
namespace tau::nodes::detail
{
    namespace
    {
        struct named_t
        {
            const char* name;
            type_e type;
            f32 initial = 0.0f;
        };

        pin_t pin(const named_t& of)
        {
            pin_t out;
            out.type = of.type;
            out.member.name = of.name;
            out.initial = {of.initial, of.initial, of.initial, of.initial};
            return out;
        }

        void add(std::vector<def_t>& out, const char* name, const char* label, const char* tooltip,
                 std::initializer_list<named_t> inputs, std::initializer_list<named_t> outputs, evaluate_fn_t evaluate)
        {
            def_t& d = out.emplace_back();
            d.type = std::string(FRAME_MODULE) + "." + name;
            d.group = "Effect";
            d.label = label;
            d.tooltip = tooltip;
            d.evaluate = evaluate;
            d.moment = true;
            for (const named_t& i : inputs) { d.inputs.push_back(pin(i)); }
            for (const named_t& o : outputs) { d.outputs.push_back(pin(o)); }
        }

        u32 mixed(u32 v)
        {
            v = v * 747796405u + 2891336453u;
            v = ((v >> ((v >> 28) + 4u)) ^ v) * 277803737u;
            return (v >> 22) ^ v;
        }
    } // namespace

    std::vector<def_t> frame_nodes()
    {
        constexpr type_e F1 = type_e::FLOAT;
        std::vector<def_t> out;
        add(out, "time", "Effect Time", "Seconds since the effect started",
            {
        },
            {{RESULT.data(), F1}}, [](const call_t& c) { c.out[0].x = static_cast<f32>(c.moment->seconds); });
        add(out, "motion", "Source Motion", "The source's way per second, its speed",
            {
        },
            {{"velocity", type_e::FLOAT3}, {"speed", F1}},
            [](const call_t& c)
            {
                c.out[0] = {c.moment->velocity, 0.0f};
                c.out[1].x = length(c.moment->velocity);
            });
        add(out, "random", "Random per Effect", "A number between the two, another one each time the effect starts",
            {
                {"least", F1, 0.0f},
                {"most",  F1, 1.0f}
        },
            {{RESULT.data(), F1}},
            [](const call_t& c)
            {
                const f32 share = static_cast<f32>(mixed(mixed(c.moment->seed) + c.salt) >> 8) * (1.0f / 16777216.0f);
                c.out[0].x = c.in[0].number.x + (c.in[1].number.x - c.in[0].number.x) * share;
            });
        return out;
    }
} // namespace tau::nodes::detail
