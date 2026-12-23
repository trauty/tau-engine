#include "tau/particles/compile.h"

#include "tau/curve.h"
#include "tau/hash.h"
#include "tau/nodes/library.h"
#include "tau/nodes/program.h"
#include "tau/nodes/types.h"
#include "tau/particles/effect.h"
#include "tau/rhi/shader_shared.h"
#include "tau/vfs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fmt/format.h>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tau::particles::detail
{
    namespace
    {
        using nodes::arg_e;
        using nodes::arg_t;
        using nodes::def_t;
        using nodes::link_t;
        using nodes::node_t;
        using nodes::passed_t;
        using nodes::pin_t;
        using nodes::program_builder_t;
        using nodes::type_e;

        constexpr std::string_view KERNELS_DIR = ".particles/";
        // a bit each in program_t::uses
        constexpr size_t MAX_INPUTS = 64;

        // what a list of steps works on: the generated function's arguments
        struct context_t
        {
            std::string_view type;
            std::string_view name;
            bool written;
        };

        struct stage_t
        {
            const char* name;
            const char* head;
            const char* begin;
            const char* end;
            std::vector<node_t> particle_emitter_t::* steps;
            std::span<const context_t> contexts;
        };

        constexpr context_t SPAWN[] = {
            {"Particle",       "p",      true},
            {"ParticleRandom", "random", true}
        };
        constexpr context_t UPDATE[] = {
            {"Particle",      "p", true },
            {"ParticleFrame", "f", false}
        };
        constexpr context_t LOOK[] = {
            {"Particle",      "p", false},
            {"ParticleFrame", "f", false},
            {"ParticleLook",  "o", true }
        };
        const stage_t STAGES[] = {
            {"Spawn",  "public void spawn(inout Particle p, inout ParticleRandom random)", nullptr,                              nullptr,
             &particle_emitter_t::spawn,                                                                                                                             SPAWN },
            {"Update", "public void update(inout Particle p, ParticleFrame f)",            nullptr,                              nullptr,
             &particle_emitter_t::update,                                                                                                                            UPDATE},
            {"Look",   "public ParticleLook look(Particle p, ParticleFrame f)",            "ParticleLook o = particle_look(p);",
             "return o;",                                                                                                                 &particle_emitter_t::look, LOOK  },
        };

        struct setting_name_t
        {
            std::string_view name;
            f32 settings_t::* value;
        };
        // particle_emitter_t's, that a link may set
        constexpr setting_name_t SETTINGS[] = {
            {"rate",            &settings_t::rate           },
            {"burst",           &settings_t::burst          },
            {"interval",        &settings_t::interval       },
            {"lifetime",        &settings_t::lifetime       },
            {"lifetime_random", &settings_t::lifetime_random},
            {"delay",           &settings_t::delay          },
            {"duration",        &settings_t::duration       },
        };

        // of types that fit
        std::string convert(const std::string& code, type_e from, type_e to)
        {
            if (from == to) { return code; }
            const u32 a = nodes::width(from);
            const u32 b = nodes::width(to);
            if (a == 1 && b == 1)
            {
                return to == type_e::BOOL ? fmt::format("({} != 0)", code) : fmt::format("{}({})", name_of(to), code);
            }
            if (a == 1) { return fmt::format("{}(float({}))", name_of(to), code); }
            if (a == 3) { return fmt::format("float4({}, 1.0f)", code); }
            return fmt::format("{}.xyz", code);
        }

        // a field's bytes in the parameters
        u32 stored_size(type_e type)
        {
            switch (type)
            {
            case type_e::TEXTURE: return 4;
            case type_e::CURVE:
            case type_e::GRADIENT: return 12;
            default: return 4 * nodes::width(type);
            }
        }

        // over what is there; true: keys were added, those there before are left behind
        bool store(block_t& block, u32 offset, type_e type, const passed_t& value)
        {
            u8* to = block.bytes.data() + offset;
            const vec4& n = value.number;
            const auto put = [to](const auto& v) { std::memcpy(to, &v, sizeof(v)); };
            switch (type)
            {
            case type_e::BOOL: put(n.x != 0.0f ? 1u : 0u); break;
            case type_e::UINT: put(static_cast<u32>(std::clamp(n.x, 0.0f, 4294967040.0f))); break;
            case type_e::INT: put(static_cast<i32>(std::clamp(n.x, -2147483648.0f, 2147483520.0f))); break;
            case type_e::TEXTURE:
            {
                put(u32(TAU_BINDLESS_NONE));
                const auto ref = std::ranges::find(block.textures, offset, &block_t::texture_ref_t::offset);
                if (ref == block.textures.end()) { block.textures.push_back({offset, value.texture}); }
                else
                {
                    ref->texture = value.texture;
                }
                break;
            }
            case type_e::CURVE:
            case type_e::GRADIENT:
            {
                const curve_t* curve = type == type_e::CURVE ? value.curve : nullptr;
                const gradient_t* gradient = type == type_e::GRADIENT ? value.gradient : nullptr;
                const u32 count = static_cast<u32>(curve ? curve->keys.size() : gradient ? gradient->keys.size() : 0);
                auto ref = std::ranges::find(block.curves, offset, &block_t::curve_ref_t::offset);
                if (ref == block.curves.end()) { ref = block.curves.insert(ref, {.offset = offset}); }
                const bool grows = count > ref->count;
                if (grows)
                {
                    ref->first = static_cast<u32>(block.keys.size());
                    block.keys.resize(block.keys.size() + count * TAU_CURVE_KEY_FLOATS);
                }
                ref->count = count;
                f32* keys = block.keys.data() + ref->first;
                if (curve) { curves::write_keys(*curve, keys); }
                if (gradient) { curves::write_keys(*gradient, keys); }
                const u32 stored[] = {0, 0, count};
                put(stored);
                return grows;
            }
            default: std::memcpy(to, &n, 4 * static_cast<size_t>(nodes::width(type))); break;
            }
            return false;
        }

        // one of a node's outputs in the generated code
        struct made_t
        {
            std::string code;
            type_e type = type_e::FLOAT;
        };

        // the output of a link to something that is the same for all particles
        std::optional<program_builder_t::made_t> frame_output(program_builder_t& frame, const link_t& link,
                                                              std::vector<issue_t>& issues)
        {
            if (!frame.per_frame(link.from))
            {
                const node_t* node = frame.node_of(link.from);
                const def_t* def = node ? frame.library.find(node->type) : nullptr;
                nodes::add_issue(
                    issues, link.to,
                    !node  ? fmt::format("What {} was linked to is gone", link.input)
                    : !def ? fmt::format("There is no node {}: renamed or removed?", node->type)
                           : fmt::format("{} is the same for all particles: {} differs from one to the next, or "
                                         "needs its own result",
                                         link.input, def->label));
                return std::nullopt;
            }
            const std::optional<program_builder_t::made_t> made = frame.output(link);
            if (made && nodes::width(made->type) == 0 && !frame.input_of(link.from)) { return std::nullopt; }
            return made;
        }

        struct compiler_t
        {
            const particle_effect_t& effect;
            const particle_emitter_t& emitter;
            const nodes::library_t& library;
            compiled_t& out;
            program_builder_t frame;

            std::unordered_map<u32, const node_t*> nodes = {};
            std::unordered_set<u32> taken = {};
            std::string fields = {};
            u32 field_count = 0;
            // by node and input
            std::unordered_map<u64, made_t> values = {};
            std::unordered_map<u32, u32> salts = {};
            std::vector<std::string> modules = {};

            const stage_t* stage = nullptr;
            std::string body = {};
            std::vector<u32> body_lines = {};
            // the value nodes there already: for the step, for the whole stage
            std::unordered_map<u32, std::vector<made_t>> made = {};
            std::unordered_map<u32, std::vector<made_t>> kept = {};
            std::vector<u32> open = {};
            u32 variables = 0;

            void issue(u32 node, std::string text) const { nodes::add_issue(out.issues, node, std::move(text)); }

            void misfit(u32 node, const pin_t& pin, type_e takes, type_e gets) const
            { issue(node, fmt::format("{} takes a {}, not a {}", pin.member.name, name_of(takes), name_of(gets))); }

            void line(u32 node, std::string_view text)
            {
                body += fmt::format("        {}\n", text);
                body_lines.push_back(node);
            }

            // an input that is the same for all particles, a field of the parameters (scalar layout: one after the
            // other); fed: what sets it, else its own value does. The code is the same either way
            made_t field(const node_t& node, u32 input, const pin_t& pin, type_e type,
                         const std::optional<program_builder_t::made_t>& fed)
            {
                const u64 key = (static_cast<u64>(node.id) << 32) | input;
                if (const auto it = values.find(key); it != values.end()) { return it->second; }

                block_t& block = out.plan.block;
                const u32 offset = static_cast<u32>(block.bytes.size());
                block.bytes.resize(offset + stored_size(type));
                passed_t value = {.number = pin.initial};
                if (const nodes::value_t* set = nodes::find(node.values, pin.member.name))
                {
                    const vec4 number = set->set.has(nodes::value_t::NUMBER) ? set->number : pin.initial;
                    value = nodes::passed(*set);
                    value.number = number;
                }
                store(block, offset, type, value);
                if (fed) { out.plan.feeds.push_back({fed->from, fed->type, type, offset}); }

                const std::string name = fmt::format("v{}", field_count++);
                made_t one = {name, type};
                const char* stored = name_of(type);
                if (type == type_e::BOOL)
                {
                    stored = "uint";
                    one.code = fmt::format("({} != 0u)", name);
                }
                else if (type == type_e::TEXTURE) { stored = "uint"; }
                else if (nodes::width(type) == 0)
                {
                    stored = "uint3";
                    one.code = fmt::format("{}({})", name_of(type), name);
                }
                fields += fmt::format("    {} {};\n", stored, name);
                values.emplace(key, one);
                return one;
            }

            const link_t* link_to(const node_t& node, const pin_t& pin) const
            { return frame.link_to(node.id, pin.member.name); }

            // what an input is linked to, one of the two; neither after an issue
            struct linked_t
            {
                std::optional<program_builder_t::made_t> fed;
                std::optional<made_t> made;

                type_e type() const { return fed ? fed->type : made->type; }
                explicit operator bool() const { return fed || made; }
            };

            linked_t linked(const node_t& node, const pin_t& pin, const link_t& link)
            {
                if (frame.per_frame(link.from)) { return {.fed = frame.output(link)}; }
                const node_t* source = frame.node_of(link.from);
                if (!source)
                {
                    issue(node.id, fmt::format("What {} was linked to is gone", pin.member.name));
                    return {};
                }
                const std::vector<made_t>* outputs = value(*source);
                if (!outputs) { return {}; }
                const def_t& def = *library.find(source->type);
                const auto name = [](const pin_t& p) -> const std::string& { return p.member.name; };
                const auto output = std::ranges::find(def.outputs, link.output, name);
                if (output == def.outputs.end())
                {
                    issue(node.id, fmt::format("{} has no output {}", def.label, link.output));
                    return {};
                }
                return {.made = (*outputs)[static_cast<size_t>(output - def.outputs.begin())]};
            }

            // the code of what is linked to an input, as its type
            std::string read(const node_t& node, u32 index, const pin_t& pin, type_e type, const linked_t& from)
            {
                if (!nodes::fits(from.type(), type))
                {
                    misfit(node.id, pin, type, from.type());
                    return "0";
                }
                if (from.fed) { return field(node, index, pin, type, from.fed).code; }
                return convert(from.made->code, from.made->type, type);
            }

            // an input's code as its type
            std::string input(const node_t& node, u32 index, const pin_t& pin)
            {
                const link_t* link = link_to(node, pin);
                if (!link) { return field(node, index, pin, pin.type, {}).code; }
                const linked_t from = linked(node, pin, *link);
                return from ? read(node, index, pin, pin.type, from) : "0";
            }

            std::vector<made_t> maths(const node_t& node, const def_t& def)
            {
                std::vector<linked_t> links;
                u32 widest = 1;
                for (const pin_t& pin : def.inputs)
                {
                    const link_t* link = link_to(node, pin);
                    links.push_back(link ? linked(node, pin, *link) : linked_t{});
                    if (links.back() && pin.type == type_e::ANY)
                    {
                        widest = std::max(widest, nodes::width(links.back().type()));
                    }
                }
                const auto type_of = [&](const pin_t& pin)
                { return pin.type == type_e::ANY ? nodes::floats(widest) : pin.type; };

                std::vector<std::string> inputs;
                for (u32 i = 0; i < def.inputs.size(); i++)
                {
                    const pin_t& pin = def.inputs[i];
                    inputs.push_back(links[i] ? read(node, i, pin, type_of(pin), links[i])
                                              : field(node, i, pin, type_of(pin), {}).code);
                }

                std::vector<made_t> outputs;
                for (u32 i = 0; i < def.outputs.size(); i++)
                {
                    std::string code;
                    // {0} .. {9}
                    for (size_t at = 0; at < def.code[i].size(); at++)
                    {
                        const char c = def.code[i][at];
                        if (c != '{')
                        {
                            code += c;
                            continue;
                        }
                        code += inputs[static_cast<size_t>(def.code[i][at + 1] - '0')];
                        at += 2;
                    }
                    const made_t one = {fmt::format("n{}", variables++), type_of(def.outputs[i])};
                    line(node.id, fmt::format("const {} {} = {};", name_of(one.type), one.code, code));
                    outputs.push_back(one);
                }
                return outputs;
            }

            // a function's arguments; its outputs are declared before it
            std::string arguments(const node_t& node, const def_t& def, std::vector<made_t>& outputs)
            {
                std::string text;
                for (const arg_t& arg : def.args)
                {
                    std::string code;
                    switch (arg.kind)
                    {
                    case arg_e::INPUT:
                    {
                        code = input(node, arg.pin, def.inputs[arg.pin]);
                        break;
                    }
                    case arg_e::OUTPUT:
                    {
                        const made_t one = {fmt::format("n{}", variables++), def.outputs[arg.pin].type};
                        line(node.id, fmt::format("{} {};", name_of(one.type), one.code));
                        code = one.code;
                        outputs[arg.pin] = one;
                        break;
                    }
                    case arg_e::SALT:
                        code = fmt::format("{}u", salts.emplace(node.id, static_cast<u32>(salts.size())).first->second);
                        break;
                    case arg_e::CONTEXT:
                    {
                        const auto it = std::ranges::find(stage->contexts, arg.type, &context_t::type);
                        if (it == stage->contexts.end() || (arg.written && !it->written))
                        {
                            issue(node.id, fmt::format("{} does not work in {}", def.label, stage->name));
                            return {};
                        }
                        code = it->name;
                        break;
                    }
                    }
                    text += text.empty() ? code : ", " + code;
                }
                return text;
            }

            void use(const def_t& def)
            {
                if (std::ranges::find(modules, def.module) == modules.end()) { modules.push_back(def.module); }
            }

            const def_t* def_of(const node_t& node)
            {
                const def_t* def = library.find(node.type);
                if (!def) { issue(node.id, fmt::format("There is no node {}: renamed or removed?", node.type)); }
                return def;
            }

            static bool takes(const def_t& def, std::string_view context)
            {
                return std::ranges::any_of(def.args, [context](const arg_t& a)
                                           { return a.kind == arg_e::CONTEXT && a.type == context; });
            }

            // whether a value changes from step to step: it reads the particle, itself or through what is linked to it.
            // One drawn at random stays as it is all through the stage
            bool changes(const node_t& node, const def_t& def)
            {
                if (takes(def, "ParticleRandom")) { return false; }
                if (takes(def, "Particle")) { return true; }
                for (const pin_t& pin : def.inputs)
                {
                    const link_t* link = link_to(node, pin);
                    if (link && made.contains(link->from)) { return true; }
                }
                return false;
            }

            // a value node's outputs, computed before the step that asks first; null after an issue
            const std::vector<made_t>* value(const node_t& node)
            {
                if (const auto it = kept.find(node.id); it != kept.end()) { return &it->second; }
                if (const auto it = made.find(node.id); it != made.end()) { return &it->second; }
                const def_t* def = def_of(node);
                if (!def) { return nullptr; }
                if (def->is_step())
                {
                    issue(node.id, fmt::format("{} is a step, it gives no value", def->label));
                    return nullptr;
                }
                if (std::ranges::find(open, node.id) != open.end())
                {
                    issue(node.id, fmt::format("{} needs its own result", def->label));
                    return nullptr;
                }
                if (!def->in_shaders())
                {
                    issue(node.id,
                          fmt::format("{} is the same for all particles, what is linked to it is not", def->label));
                    return nullptr;
                }

                const size_t issues = out.issues.size();
                open.push_back(node.id);
                std::vector<made_t> outputs(def->outputs.size());
                if (def->is_math()) { outputs = maths(node, *def); }
                else
                {
                    use(*def);
                    const std::string args = arguments(node, *def, outputs);
                    if (def->returns)
                    {
                        outputs[0] = {fmt::format("n{}", variables++), def->outputs[0].type};
                        line(node.id, fmt::format("const {} {} = {}({});", name_of(outputs[0].type), outputs[0].code,
                                                  def->call, args));
                    }
                    else
                    {
                        line(node.id, fmt::format("{}({});", def->call, args));
                    }
                }
                open.pop_back();
                if (out.issues.size() != issues) { return nullptr; }
                auto& where = changes(node, *def) ? made : kept;
                return &where.emplace(node.id, std::move(outputs)).first->second;
            }

            void step(const node_t& node)
            {
                const def_t* def = def_of(node);
                if (!def) { return; }
                if (!def->is_step())
                {
                    issue(node.id, fmt::format("{} is a value, not a step", def->label));
                    return;
                }
                use(*def);
                made.clear();
                std::vector<made_t> none;
                const std::string args = arguments(node, *def, none);
                line(node.id, fmt::format("{}({});", def->call, args));
            }

            void check_ids()
            {
                const auto take = [&](u32 id)
                {
                    if (id == 0) { issue(emitter.id, "A node without an id"); }
                    else if (!taken.insert(id).second) { issue(id, "Two nodes share an id"); }
                };
                for (const particle_emitter_t& e : effect.emitters)
                {
                    take(e.id);
                    for (const stage_t& s : STAGES)
                    {
                        for (const node_t& node : e.*s.steps) { take(node.id); }
                    }
                }
                for (const node_t& node : effect.nodes) { take(node.id); }
                for (const particle_child_t& c : effect.effects) { take(c.id); }
                for (const nodes::input_t& i : effect.inputs) { take(i.id); }
                if (effect.inputs.size() > MAX_INPUTS)
                {
                    issue(effect.inputs[MAX_INPUTS].id, fmt::format("More than {} exposed values", MAX_INPUTS));
                }
            }

            // the emitter's own inputs
            void settings()
            {
                for (const link_t& link : effect.links)
                {
                    if (link.to != emitter.id) { continue; }
                    const auto setting = std::ranges::find(SETTINGS, link.input, &setting_name_t::name);
                    if (setting == std::end(SETTINGS))
                    {
                        issue(emitter.id, fmt::format("An emitter has no input {}", link.input));
                        continue;
                    }
                    if (const auto from = frame_output(frame, link, out.issues))
                    {
                        out.plan.setting_feeds.push_back({from->from, from->type, setting->value});
                    }
                }
            }

            void run()
            {
                check_ids();
                out.plan.settings = settings_of(emitter);
                settings();
                std::string functions;
                std::vector<u32> function_lines;
                const auto text = [&](std::string_view t)
                {
                    functions += t;
                    functions += '\n';
                    function_lines.push_back(0);
                };
                for (const stage_t& s : STAGES)
                {
                    stage = &s;
                    body.clear();
                    body_lines.clear();
                    made.clear();
                    kept.clear();
                    variables = 0;
                    for (const node_t& node : emitter.*s.steps) { step(node); }

                    text("");
                    text(std::string("    ") + s.head);
                    text("    {");
                    if (s.begin) { text(std::string("        ") + s.begin); }
                    functions += body;
                    function_lines.insert(function_lines.end(), body_lines.begin(), body_lines.end());
                    if (s.end) { text(std::string("        ") + s.end); }
                    text("    }");
                }
                if (!out.issues.empty()) { return; }

                if (out.plan.block.bytes.empty())
                {
                    out.plan.block.bytes.resize(sizeof(u32));
                    fields += "    uint none;\n";
                }
                std::ranges::sort(modules);
                std::string head = "// generated by the cooker from particle effects\nimport tau_particle_sim;\n";
                for (const std::string& module : modules) { head += fmt::format("import {};\n", module); }
                head += "\npublic struct Emitter : IParticleClass\n{\n" + fields;

                const auto entry = [](std::string_view name, std::string_view call)
                {
                    return fmt::format("\n[shader(\"compute\")]\n[numthreads({}, 1, 1)]\n"
                                       "void {}(uint3 gid: SV_GroupID, uint lane: SV_GroupIndex)\n"
                                       "{{ {}<Emitter>(gid, lane); }}\n",
                                       u32(TAU_PARTICLE_BLOCK), name, call);
                };
                out.source = head + functions + "};\n" + entry(KERNEL_UPDATE, "particle_update") +
                             entry(KERNEL_LOOK, "particle_look_group");
                out.lines.assign(static_cast<size_t>(std::ranges::count(head, '\n')), 0);
                out.lines.insert(out.lines.end(), function_lines.begin(), function_lines.end());
                out.plan.hash = std::max<u64>(hash_string64(out.source), 1);

                // as the exposed values are until something sets them
                std::vector<passed_t> inputs;
                for (const nodes::input_t& i : effect.inputs) { inputs.push_back(nodes::passed(i)); }
                std::vector<passed_t> registers;
                nodes::run(out.plan.frame, inputs, {}, registers);
                feed(out.plan, registers, out.plan.block);
                feed(out.plan, registers, out.plan.settings);
            }
        };
    } // namespace

    settings_t settings_of(const particle_emitter_t& e)
    { return {e.rate, static_cast<f32>(e.burst), e.interval, e.lifetime, e.lifetime_random, e.delay, e.duration}; }

    bool feed(const plan_t& plan, std::span<const nodes::passed_t> registers, block_t& block)
    {
        bool grew = false;
        for (const plan_t::feed_t& f : plan.feeds)
        {
            const passed_t& from = registers[f.from];
            if (f.is == f.as)
            {
                grew = store(block, f.offset, f.as, from) || grew;
                continue;
            }
            store(block, f.offset, f.as, {.number = nodes::converted(from.number, f.is, f.as)});
        }
        return grew;
    }

    void feed(const plan_t& plan, std::span<const nodes::passed_t> registers, settings_t& settings)
    {
        for (const plan_t::setting_feed_t& f : plan.setting_feeds)
        {
            const f32 value = nodes::converted(registers[f.from].number, f.is, type_e::FLOAT).x;
            settings.*f.to = std::isfinite(value) ? value : 0.0f;
        }
    }

    compiled_t compile(const particle_effect_t& effect, u32 emitter, const nodes::library_t& library)
    {
        compiled_t out;
        compiler_t{
            .effect = effect,
            .emitter = effect.emitters[emitter],
            .library = library,
            .out = out,
            .frame = {library, effect.inputs, effect.nodes, effect.links, out.plan.frame, out.issues},
        }
            .run();
        return out;
    }

    child_plan_t compile_child(const particle_effect_t& effect, u32 child, const nodes::library_t& library)
    {
        child_plan_t out;
        program_builder_t frame = {library, effect.inputs, effect.nodes, effect.links, out.frame, out.issues};
        for (const link_t& link : effect.links)
        {
            if (link.to != effect.effects[child].id) { continue; }
            if (const auto made = frame_output(frame, link, out.issues))
            {
                out.feeds.push_back({link.input, made->from, made->type});
            }
        }
        return out;
    }

    void give_ids(particle_effect_t& effect)
    {
        std::vector<u32*> ids;
        const auto add = [&](std::vector<node_t>& list)
        {
            for (node_t& node : list) { ids.push_back(&node.id); }
        };
        for (particle_emitter_t& e : effect.emitters)
        {
            ids.push_back(&e.id);
            for (const stage_t& s : STAGES) { add(e.*s.steps); }
        }
        add(effect.nodes);
        for (particle_child_t& c : effect.effects) { ids.push_back(&c.id); }
        for (nodes::input_t& i : effect.inputs) { ids.push_back(&i.id); }

        u32 last = 0;
        for (const u32* id : ids) { last = std::max(last, *id); }
        std::unordered_set<u32> taken;
        for (u32* id : ids)
        {
            if (*id == 0 || taken.contains(*id)) { *id = ++last; }
            taken.insert(*id);
        }
    }

    std::string kernels_path(std::string_view name_space, u64 hash)
    { return vfs::asset_path(name_space, fmt::format("{}{:016x}.slang", KERNELS_DIR, hash)); }

    bool is_kernels_path(std::string_view vfs_path)
    {
        const std::optional<vfs::asset_path_parts_t> parts = vfs::split_asset_path(vfs_path);
        return parts && parts->rel.starts_with(KERNELS_DIR);
    }
} // namespace tau::particles::detail
