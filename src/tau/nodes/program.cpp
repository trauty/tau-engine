#include "tau/nodes/program.h"

#include <algorithm>
#include <fmt/format.h>
#include <utility>

namespace tau::nodes
{
    void add_issue(std::vector<issue_t>& issues, u32 node, std::string text)
    {
        const auto same = [&](const issue_t& i) { return i.node == node && i.text == text; };
        if (std::ranges::none_of(issues, same)) { issues.push_back({node, std::move(text)}); }
    }

    passed_t passed(const value_t& value) { return {value.number, value.texture, &value.curve, &value.gradient}; }
    passed_t passed(const input_t& input) { return {input.number, input.texture, &input.curve, &input.gradient}; }

    void run(const program_t& program, std::span<const passed_t> inputs, const moment_t& moment,
             std::vector<passed_t>& out)
    {
        const auto own = static_cast<std::ptrdiff_t>(std::min(inputs.size(), program.registers.size()));
        out.assign(inputs.begin(), inputs.begin() + own);
        out.insert(out.end(), program.registers.begin() + own, program.registers.end());
        for (const program_t::op_t& op : program.ops)
        {
            std::array<passed_t, call_t::MAX_INPUTS> in;
            for (u32 i = 0; i < op.inputs; i++)
            {
                const program_t::read_t& r = op.in[i];
                in[i] = out[r.from];
                if (width(r.as) != 0) { in[i].number = converted(in[i].number, r.is, r.as); }
            }
            std::array<vec4, call_t::MAX_OUTPUTS> results;
            op.evaluate(
                {.in = in.data(), .width = op.width, .salt = op.salt, .moment = &moment, .out = results.data()});
            for (u32 i = 0; i < op.outputs; i++) { out[op.out + i].number = results[i]; }
        }
    }

    program_builder_t::program_builder_t(const library_t& library_, std::span<const input_t> inputs_,
                                         std::span<const node_t> nodes_, std::span<const link_t> links_,
                                         program_t& program_, std::vector<issue_t>& issues_)
        : library(library_), inputs(inputs_), nodes(nodes_), links(links_), program(program_), issues(issues_)
    {
        for (const input_t& i : inputs) { program.registers.push_back(passed(i)); }
    }

    const link_t* program_builder_t::link_to(u32 node, std::string_view input) const
    {
        const auto it = std::ranges::find_if(links, [&](const link_t& l) { return l.to == node && l.input == input; });
        return it != links.end() ? &*it : nullptr;
    }

    const input_t* program_builder_t::input_of(u32 id) const
    {
        const auto it = std::ranges::find(inputs, id, &input_t::id);
        return it != inputs.end() ? &*it : nullptr;
    }

    const node_t* program_builder_t::node_of(u32 id) const
    {
        const auto it = std::ranges::find(nodes, id, &node_t::id);
        return it != nodes.end() ? &*it : nullptr;
    }

    bool program_builder_t::per_frame(u32 from)
    {
        if (input_of(from)) { return true; }
        // while it is looked at: no, so a circle ends here
        const auto [known, added] = m_per_frame.try_emplace(from, false);
        if (!added) { return known->second; }
        const node_t* node = node_of(from);
        const def_t* def = node ? library.find(node->type) : nullptr;
        if (!def || !def->evaluate) { return false; }
        for (const pin_t& pin : def->inputs)
        {
            const link_t* link = link_to(node->id, pin.member.name);
            if (link && !per_frame(link->from)) { return false; }
        }
        m_per_frame[from] = true;
        return true;
    }

    u32 program_builder_t::constant(const node_t& node, const pin_t& pin)
    {
        const value_t* set = find(node.values, pin.member.name);
        passed_t value = {.number = pin.initial};
        if (set)
        {
            // the graph may go before the program does
            const value_t& held = *program.held.emplace_back(std::make_unique<const value_t>(*set));
            if (held.set.has(value_t::NUMBER)) { value.number = held.number; }
            value.texture = held.texture;
            value.curve = &held.curve;
            value.gradient = &held.gradient;
        }
        program.registers.push_back(value);
        return static_cast<u32>(program.registers.size() - 1);
    }

    std::optional<program_builder_t::made_t> program_builder_t::output(const link_t& link)
    {
        if (const input_t* input = input_of(link.from))
        {
            const u32 index = static_cast<u32>(input - inputs.data());
            if (index < 64) { program.uses |= u64(1) << index; }
            return made_t{index, type_of(input->type)};
        }
        const node_t* node = node_of(link.from);
        if (!node)
        {
            add_issue(issues, link.to, fmt::format("What {} was linked to is gone", link.input));
            return std::nullopt;
        }
        const std::vector<made_t>* made = make(*node);
        if (!made) { return std::nullopt; }
        const def_t& def = *library.find(node->type);
        for (size_t i = 0; i < def.outputs.size(); i++)
        {
            if (def.outputs[i].member.name == link.output) { return (*made)[i]; }
        }
        add_issue(issues, link.to, fmt::format("{} has no output {}", def.label, link.output));
        return std::nullopt;
    }

    const std::vector<program_builder_t::made_t>* program_builder_t::make(const node_t& node)
    {
        if (const auto it = m_made.find(node.id); it != m_made.end()) { return &it->second; }
        const def_t& def = *library.find(node.type);
        const size_t before = issues.size();

        program_t::op_t op = {.evaluate = def.evaluate,
                              .salt = node.id,
                              .inputs = static_cast<u32>(def.inputs.size()),
                              .outputs = static_cast<u32>(def.outputs.size())};
        std::array<std::optional<made_t>, call_t::MAX_INPUTS> linked;
        for (u32 i = 0; i < op.inputs; i++)
        {
            const link_t* link = link_to(node.id, def.inputs[i].member.name);
            if (!link) { continue; }
            linked[i] = output(*link);
            if (linked[i] && def.inputs[i].type == type_e::ANY)
            {
                op.width = std::max(op.width, width(linked[i]->type));
            }
        }
        const auto type_of = [&](const pin_t& pin) { return pin.type == type_e::ANY ? floats(op.width) : pin.type; };
        for (u32 i = 0; i < op.inputs; i++)
        {
            const pin_t& pin = def.inputs[i];
            const type_e as = type_of(pin);
            if (!linked[i])
            {
                op.in[i] = {constant(node, pin), as, as};
                continue;
            }
            if (!fits(linked[i]->type, as))
            {
                add_issue(
                    issues, node.id,
                    fmt::format("{} takes a {}, not a {}", pin.member.name, name_of(as), name_of(linked[i]->type)));
            }
            op.in[i] = {linked[i]->from, linked[i]->type, as};
        }
        if (issues.size() != before) { return nullptr; }

        op.out = static_cast<u32>(program.registers.size());
        std::vector<made_t> made;
        for (const pin_t& pin : def.outputs)
        {
            made.push_back({static_cast<u32>(program.registers.size()), type_of(pin)});
            program.registers.emplace_back();
        }
        program.ops.push_back(op);
        program.moment = program.moment || def.moment;
        return &m_made.emplace(node.id, std::move(made)).first->second;
    }
} // namespace tau::nodes
