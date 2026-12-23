#include "tau/particles/compile.h"

#include "tau/hash.h"
#include "tau/nodes/library.h"
#include "tau/particles/effect.h"
#include "tau/rhi/shader_shared.h"
#include "tau/vfs.h"

#include <algorithm>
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
        using nodes::pin_t;
        using type_e = shader_member_type_e;

        constexpr std::string_view KERNELS_DIR = ".particles/";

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

        u32 width(type_e type)
        {
            switch (type)
            {
            case type_e::FLOAT2: return 2;
            case type_e::FLOAT3: return 3;
            case type_e::FLOAT4: return 4;
            default: return 1;
            }
        }

        type_e floats(u32 count)
        {
            constexpr type_e OF[] = {type_e::FLOAT, type_e::FLOAT2, type_e::FLOAT3, type_e::FLOAT4};
            return OF[std::clamp(count, 1u, 4u) - 1];
        }

        const char* name_of(type_e type)
        {
            switch (type)
            {
            case type_e::FLOAT: return "float";
            case type_e::FLOAT2: return "float2";
            case type_e::FLOAT3: return "float3";
            case type_e::FLOAT4: return "float4";
            case type_e::INT: return "int";
            case type_e::UINT: return "uint";
            case type_e::BOOL: return "bool";
            default: return "?";
            }
        }

        // nullopt: does not fit
        std::optional<std::string> convert(const std::string& code, type_e from, type_e to)
        {
            if (from == to) { return code; }
            const u32 a = width(from);
            const u32 b = width(to);
            if (a == 1 && b == 1)
            {
                return to == type_e::BOOL ? fmt::format("({} != 0)", code) : fmt::format("{}({})", name_of(to), code);
            }
            if (a == 1) { return fmt::format("{}(float({}))", name_of(to), code); }
            if (a == 3 && b == 4) { return fmt::format("float4({}, 1.0f)", code); }
            if (a == 4 && b == 3) { return fmt::format("{}.xyz", code); }
            return std::nullopt;
        }

        // one of a node's outputs in the generated code
        struct made_t
        {
            std::string code;
            type_e type = type_e::FLOAT;
        };

        struct compiler_t
        {
            const particle_effect_t& effect;
            const particle_emitter_t& emitter;
            const nodes::library_t& library;
            compiled_t& out;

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

            void issue(u32 node, std::string text) const
            {
                const auto same = [&](const issue_t& i) { return i.node == node && i.text == text; };
                if (std::ranges::none_of(out.issues, same)) { out.issues.push_back({node, std::move(text)}); }
            }

            void line(u32 node, std::string_view text)
            {
                body += fmt::format("        {}\n", text);
                body_lines.push_back(node);
            }

            template <typename T>
            u32 put(T value)
            {
                const u32 at = static_cast<u32>(out.params.size());
                out.params.resize(at + sizeof(T));
                std::memcpy(out.params.data() + at, &value, sizeof(T));
                return at;
            }

            // an input nothing is linked to: a field of the parameters (scalar layout: one after the other)
            made_t field(const node_t& node, u32 input, const pin_t& pin, type_e type)
            {
                const u64 key = (static_cast<u64>(node.id) << 32) | input;
                if (const auto it = values.find(key); it != values.end()) { return it->second; }

                static const u32 number_field = reflection_index("number");
                static const u32 texture_field = reflection_index("texture");
                const auto set = std::ranges::find(node.values, pin.member.name, &nodes::value_t::input);
                const bool has = set != node.values.end();
                const vec4 number = has && set->set.has(number_field) ? set->number : pin.initial;

                made_t field = {fmt::format("v{}", field_count++), type};
                const char* stored = name_of(type);
                if (pin.member.edit == shader_member_edit_e::TEXTURE)
                {
                    const u32 at = put<u32>(TAU_BINDLESS_NONE);
                    if (has && set->set.has(texture_field) && set->texture.is_valid())
                    {
                        out.textures.push_back({at, set->texture});
                    }
                }
                else if (type == type_e::BOOL)
                {
                    put<u32>(number.x != 0.0f ? 1u : 0u);
                    stored = "uint";
                }
                else if (type == type_e::UINT)
                {
                    put<u32>(static_cast<u32>(std::clamp(number.x, 0.0f, 4294967040.0f)));
                }
                else if (type == type_e::INT)
                {
                    put<i32>(static_cast<i32>(std::clamp(number.x, -2147483648.0f, 2147483520.0f)));
                }
                else
                {
                    const f32 all[] = {number.x, number.y, number.z, number.w};
                    for (u32 i = 0; i < width(type); i++) { put<f32>(all[i]); }
                }
                fields += fmt::format("    {} {};\n", stored, field.code);
                if (type == type_e::BOOL) { field.code = fmt::format("({} != 0u)", field.code); }
                values.emplace(key, field);
                return field;
            }

            static u32 reflection_index(std::string_view name)
            {
                const reflection::type_t& type = *reflection::type_of<nodes::value_t>();
                const auto it = std::ranges::find_if(type.fields, [name](const auto& f) { return name == f.name; });
                return static_cast<u32>(it - type.fields.begin());
            }

            const link_t* link_to(const node_t& node, const std::string& input) const
            {
                const auto it = std::ranges::find_if(effect.links, [&](const link_t& l)
                                                     { return l.to == node.id && l.input == input; });
                return it != effect.links.end() ? &*it : nullptr;
            }

            // what is linked to an input; nullopt: nothing, or an issue
            std::optional<made_t> linked(const node_t& node, const pin_t& pin)
            {
                const link_t* link = link_to(node, pin.member.name);
                if (!link) { return std::nullopt; }
                if (pin.member.edit == shader_member_edit_e::TEXTURE)
                {
                    issue(node.id, fmt::format("{} takes a texture, not a value", pin.member.name));
                    return std::nullopt;
                }
                const auto source = std::ranges::find(effect.values, link->from, &node_t::id);
                if (source == effect.values.end())
                {
                    issue(node.id, fmt::format("What {} was linked to is gone", pin.member.name));
                    return std::nullopt;
                }
                const std::vector<made_t>* outputs = value(*source);
                if (!outputs) { return std::nullopt; }
                const def_t& def = *library.find(source->type);
                const auto name = [](const pin_t& p) -> const std::string& { return p.member.name; };
                const auto output = std::ranges::find(def.outputs, link->output, name);
                if (output == def.outputs.end())
                {
                    issue(node.id, fmt::format("{} has no output {}", def.label, link->output));
                    return std::nullopt;
                }
                return (*outputs)[static_cast<size_t>(output - def.outputs.begin())];
            }

            // an input's code as its type; empty after an issue
            std::string input(const node_t& node, u32 index, const pin_t& pin, type_e type)
            {
                const size_t issues = out.issues.size();
                const std::optional<made_t> from = linked(node, pin);
                if (out.issues.size() != issues) { return {}; }
                if (!from) { return field(node, index, pin, type).code; }
                const std::optional<std::string> code = convert(from->code, from->type, type);
                if (!code)
                {
                    issue(node.id,
                          fmt::format("{} takes a {}, not a {}", pin.member.name, name_of(type), name_of(from->type)));
                }
                return code.value_or(std::string{});
            }

            std::vector<made_t> maths(const node_t& node, const def_t& def)
            {
                std::vector<std::optional<made_t>> links;
                u32 widest = 1;
                for (const pin_t& pin : def.inputs)
                {
                    links.push_back(linked(node, pin));
                    if (links.back() && pin.member.type == type_e::UNKNOWN)
                    {
                        widest = std::max(widest, width(links.back()->type));
                    }
                }
                const auto type_of = [&](const pin_t& pin)
                { return pin.member.type == type_e::UNKNOWN ? floats(widest) : pin.member.type; };

                std::vector<std::string> inputs;
                for (u32 i = 0; i < def.inputs.size(); i++)
                {
                    const pin_t& pin = def.inputs[i];
                    if (!links[i])
                    {
                        inputs.push_back(field(node, i, pin, type_of(pin)).code);
                        continue;
                    }
                    const std::optional<std::string> code = convert(links[i]->code, links[i]->type, type_of(pin));
                    if (!code)
                    {
                        issue(node.id, fmt::format("{} takes a {}, not a {}", pin.member.name, name_of(type_of(pin)),
                                                   name_of(links[i]->type)));
                    }
                    inputs.push_back(code.value_or("0"));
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
                        const pin_t& pin = def.inputs[arg.pin];
                        code = input(node, arg.pin, pin, pin.member.type);
                        break;
                    }
                    case arg_e::OUTPUT:
                    {
                        const made_t one = {fmt::format("n{}", variables++), def.outputs[arg.pin].member.type};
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
                    const link_t* link = link_to(node, pin.member.name);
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
                        outputs[0] = {fmt::format("n{}", variables++), def->outputs[0].member.type};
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
                for (const node_t& node : effect.values) { take(node.id); }
            }

            void run()
            {
                check_ids();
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

                if (out.params.empty())
                {
                    put<u32>(0);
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
                out.hash = std::max<u64>(hash_string64(out.source), 1);
            }
        };
    } // namespace

    compiled_t compile(const particle_effect_t& effect, u32 emitter, const nodes::library_t& library)
    {
        compiled_t out;
        compiler_t{.effect = effect, .emitter = effect.emitters[emitter], .library = library, .out = out}.run();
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
        add(effect.values);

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
