#include "effect_inspector.h"

#include "imgui.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/effect_edit.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/node_edit.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/panels/particle_graph.h"
#include "tau-editor/particle_edit.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/nodes/library.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/reflection.h"
#include "tau/world.h"

#include <algorithm>
#include <cfloat>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

namespace tau::editor::effect_inspector
{
    namespace
    {
        using effect_edit::kind_e;

        constexpr std::string_view CHILD_SKIP[] = {"values"};

        struct state_t
        {
            // the graph's: a node to go to once all is drawn, 0: none
            u32 show = 0;
            // an exposed value's name while it is typed, 0: none is
            u32 naming = 0;
            asset_handle_t naming_in;
            i32 naming_frame = 0;
            std::string name;
        };
        state_t g;

        // "Smoke > Update > Gravity": "Gravity"
        std::string last_of(const std::string& place)
        {
            const size_t at = place.rfind(" > ");
            return at == std::string::npos ? place : place.substr(at + 3);
        }

        const nodes::link_t* link_to(const particle_effect_t& effect, u32 id, std::string_view input)
        {
            const auto it = std::ranges::find_if(effect.links, [&](const nodes::link_t& l)
                                                 { return l.to == id && l.input == input; });
            return id != 0 && it != effect.links.end() ? &*it : nullptr;
        }

        // the value's widget with a button after it
        template <typename F>
        bool value_row(const char* id, bool button, const char* icon, const char* tooltip, F&& draw)
        {
            const f32 size = ImGui::GetFrameHeight();
            const f32 right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            bool pressed = false;
            ImGui::PushID(id);
            widgets::push_row_end(size + theme::space(theme::space_e::XXS));
            ImGui::BeginGroup();
            draw();
            ImGui::EndGroup();
            widgets::pop_row_end();
            if (button)
            {
                ImGui::SameLine();
                ImGui::SetCursorScreenPos({right - size, ImGui::GetCursorScreenPos().y});
                pressed = widgets::icon_button("##button", icon, tooltip);
            }
            ImGui::PopID();
            return pressed;
        }

        // an input's row that a link sets: where from, a press goes there
        void link_row(const particle_effect_t& effect, const nodes::link_t& link, const char* label)
        {
            const bool starts = link.input == particles::detail::STARTED_BY;
            const std::string place = particles::detail::place_of(effect, link.from, nodes::library());
            std::string from = starts ? particle_edit::starter_name(effect, link.from) : last_of(place);
            const auto node = std::ranges::find(effect.nodes, link.from, &nodes::node_t::id);
            const nodes::def_t* def = node != effect.nodes.end() ? nodes::library().find(node->type) : nullptr;
            if (def && def->outputs.size() > 1) { from += " > " + node_edit::label_of(link.output); }

            ImGui::PushID(label);
            widgets::label_column(label);
            ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, {0.0f, 0.5f});
            if (ImGui::Button((from + "##from").c_str(), {-FLT_MIN, 0.0f})) { g.show = link.from; }
            ImGui::PopStyleVar();
            if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Set by a link, press to go to its node"); }
            ImGui::PopID();
        }

        // a struct's fields, those a link sets as that
        bool draw_settings(world_t& world, const particle_effect_t& effect, u32 id, reflection::ref_t object,
                           std::span<const std::string_view> skip = {})
        {
            bool changed = false;
            for (const reflection::field_t& field : object.type->fields)
            {
                if (field.hidden || std::ranges::find(skip, field.name) != skip.end()) { continue; }
                if (const nodes::link_t* link = link_to(effect, id, field.name))
                {
                    link_row(effect, *link, field.label);
                }
                else
                {
                    changed = panels::draw_field(world, object, field) || changed;
                }
            }
            return changed;
        }

        bool draw_emitter(world_t& world, const particle_effect_t& effect, particle_emitter_t& e)
        {
            // its steps are the graph's
            std::vector<std::string_view> skip = particle_edit::unused_fields(effect, e);
            for (const reflection::field_t& field : reflection::type_of<particle_emitter_t>()->fields)
            {
                if (field.type->kind == reflection::kind_e::LIST) { skip.push_back(field.name); }
            }
            if (const nodes::link_t* link = link_to(effect, e.id, particles::detail::STARTED_BY))
            {
                link_row(effect, *link, "Started By");
            }
            return draw_settings(world, effect, e.id, reflection::ref_of(e), skip);
        }

        bool draw_child(world_t& world, const particle_effect_t& effect, particle_child_t& c)
        {
            bool changed = draw_settings(world, effect, c.id, reflection::ref_of(c), CHILD_SKIP);
            const particle_effect_t* played = data::get(c.effect);
            if (!played || (played->inputs.empty() && c.values.empty())) { return changed; }
            ImGui::SeparatorText("Exposed Values");
            const auto linked = [&](const nodes::input_t& input)
            {
                const nodes::link_t* link = link_to(effect, c.id, input.name);
                if (link) { link_row(effect, *link, input.name.c_str()); }
                return link != nullptr;
            };
            return draw_values(world, c.effect, c.values, linked) || changed;
        }

        // --- the whole effect

        bool draw_exposed_list(world_t& world, std::vector<nodes::input_t>& inputs)
        {
            bool changed = false;
            size_t up = 0;
            for (size_t i = 0; i < inputs.size(); i++)
            {
                nodes::input_t& input = inputs[i];
                const auto draw = [&]
                {
                    ImGui::BeginGroup();
                    changed = node_edit::draw_value(world, input.name.c_str(), input, input) || changed;
                    ImGui::EndGroup();
                    const bool plot = input.type == nodes::input_e::CURVE || input.type == nodes::input_e::GRADIENT;
                    if (!plot) { widgets::field_tooltip(input.tooltip.c_str()); }
                };
                ImGui::PushID(static_cast<i32>(i));
                if (value_row("input", i > 0, "move_up", "Move up, in sources too", draw)) { up = i; }
                ImGui::PopID();
            }
            if (up > 0) { std::swap(inputs[up], inputs[up - 1]); }
            return changed || up > 0;
        }

        // the label of what changed, empty: nothing
        std::string draw_effect(world_t& world, particle_effect_t& effect)
        {
            std::string changed;
            const auto section = [&](const char* kind, size_t i, const std::string& name, const auto& draw)
            {
                const std::string label = name.empty() ? kind + (" " + std::to_string(i + 1)) : name;
                ImGui::PushID(kind);
                ImGui::PushID(static_cast<i32>(i));
                // a new name leaves it open
                const std::string header = label + "###header";
                if (widgets::collapsing_header(header.c_str(), ImGuiTreeNodeFlags_DefaultOpen, "particles") && draw())
                {
                    changed = "Change " + label;
                }
                ImGui::PopID();
                ImGui::PopID();
            };

            if (!effect.inputs.empty() &&
                widgets::collapsing_header("Exposed Values", ImGuiTreeNodeFlags_DefaultOpen, "exposed_value") &&
                draw_exposed_list(world, effect.inputs))
            {
                changed = "Change Exposed Values";
            }
            for (size_t i = 0; i < effect.emitters.size(); i++)
            {
                particle_emitter_t& e = effect.emitters[i];
                section("Emitter", i, e.name, [&] { return draw_emitter(world, effect, e); });
            }
            for (size_t i = 0; i < effect.effects.size(); i++)
            {
                particle_child_t& c = effect.effects[i];
                section("Effect", i, c.name, [&] { return draw_child(world, effect, c); });
            }
            if (effect.emitters.empty() && effect.effects.empty())
            {
                ImGui::TextDisabled("Nothing plays: add an emitter in its graph");
            }
            return changed;
        }

        // --- one of its graph

        void draw_heading(const particle_effect_t& effect, u32 id, std::string_view icon, const std::string& where,
                          const std::string& about)
        {
            const std::string label = effect_edit::label_of(id);
            ImFont* heading = theme::heading_font();
            if (heading) { ImGui::PushFont(heading, 0.0f); }
            ImGui::TextUnformatted((icon.empty() ? label : icons::label(icon, label)).c_str());
            if (heading) { ImGui::PopFont(); }

            std::string place = where;
            for (const nodes::group_t& group : effect.groups)
            {
                if (std::ranges::find(group.nodes, id) == group.nodes.end()) { continue; }
                place += " in " + effect_edit::label_of(group.id);
            }
            ImGui::TextDisabled("%s", place.c_str());
            if (!about.empty())
            {
                ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::TEXT_SECONDARY));
                ImGui::TextWrapped("%s", about.c_str());
                ImGui::PopStyleColor();
            }
            const std::string wrong = effect_edit::wrong_of(id);
            if (!wrong.empty()) { widgets::warning(wrong); }
            ImGui::Separator();
        }

        bool draw_node(world_t& world, const particle_effect_t& effect, nodes::node_t& node)
        {
            const nodes::def_t* def = nodes::library().find(node.type);
            if (!def) { return false; }
            bool changed = false;
            for (const nodes::pin_t& p : def->inputs)
            {
                if (!node_edit::has_value(p)) { continue; }
                const std::string& name = p.member.name;
                if (const nodes::link_t* link = link_to(effect, node.id, name))
                {
                    link_row(effect, *link, node_edit::label_of(name).c_str());
                    continue;
                }
                const bool set = nodes::find(node.values, name) != nullptr;
                const auto draw = [&]
                {
                    if (set) { panels::mark_override(); }
                    ImGui::BeginGroup();
                    changed = node_edit::draw_value(world, p, node) || changed;
                    ImGui::EndGroup();
                    const bool plot = p.type == nodes::type_e::CURVE || p.type == nodes::type_e::GRADIENT;
                    if (!plot) { widgets::field_tooltip(p.member.tooltip.c_str()); }
                };
                if (value_row(name.c_str(), set, "reset", "Reset: the node's own", draw))
                {
                    std::erase_if(node.values, [&name](const nodes::value_t& v) { return v.input == name; });
                    changed = true;
                }
            }
            return changed;
        }

        // its name and the ones it had: true: changed, a new name is an edit of its own
        bool draw_names(world_t& world, u32 id, nodes::input_t& input)
        {
            std::string typed = g.naming == id ? g.name : input.name;
            widgets::text_edit("Name", typed);
            if (ImGui::IsItemActive())
            {
                g.naming = id;
                g.naming_in = effect_edit::effect();
                g.naming_frame = ImGui::GetFrameCount();
                g.name = typed;
            }
            else if (g.naming == id) { g.naming = 0; }
            const bool done = ImGui::IsItemDeactivatedAfterEdit();
            if (ImGui::IsItemHovered()) { ImGui::SetTooltip("What sources and the game know it by"); }
            if (done)
            {
                effect_edit::rename(world, id, typed);
                return false;
            }

            bool changed = false;
            for (size_t i = 0; i < input.former.size(); i++)
            {
                const std::string name = input.former[i];
                const auto draw = [&]
                {
                    widgets::label_column(i == 0 ? "Earlier Names" : "##earlier");
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted(name.c_str());
                    widgets::field_tooltip("Values and links that sources and effects have under it still reach it");
                };
                if (value_row(name.c_str(), true, "remove", "Forget: what is set under it is lost", draw))
                {
                    input.former.erase(input.former.begin() + static_cast<std::ptrdiff_t>(i));
                    changed = true;
                    break;
                }
            }
            return changed;
        }

        bool draw_group(world_t& world, nodes::group_t& group)
        {
            const reflection::ref_t object = reflection::ref_of(group);
            bool changed = false;
            for (const reflection::field_t& field : object.type->fields)
            {
                if (field.hidden) { continue; }
                changed = (field.name == "comment" ? widgets::text_edit(field.label, group.comment, 5)
                                                   : panels::draw_field(world, object, field)) ||
                          changed;
            }
            return changed;
        }

        void draw_selected(world_t& world, u32 id)
        {
            const effect_edit::found_t f = effect_edit::find(id);
            particle_effect_t& effect = effect_edit::value();
            const std::string label = effect_edit::label_of(id);
            effect_edit::watch(world);
            bool changed = false;
            // each one's folds are its own
            ImGui::PushID(static_cast<i32>(id));
            switch (f.kind)
            {
            case kind_e::EMITTER:
                draw_heading(effect, id, "particles", "Emitter", "Particles of one kind");
                changed = draw_emitter(world, effect, effect.emitters[f.index]);
                break;
            case kind_e::CHILD:
                draw_heading(effect, id, "particles", "Effect", "Another effect, played along");
                changed = draw_child(world, effect, effect.effects[f.index]);
                break;
            case kind_e::STEP:
            case kind_e::NODE:
            {
                nodes::node_t& node = *effect_edit::node_of(id);
                const nodes::def_t* def = nodes::library().find(node.type);
                const std::string place = particles::detail::place_of(effect, id, nodes::library());
                const std::string where = f.kind == kind_e::NODE ? "Value" : place.substr(0, place.rfind(" > "));
                draw_heading(effect, id, {}, where, def ? def->tooltip : std::string());
                changed = draw_node(world, effect, node);
                break;
            }
            case kind_e::INPUT:
            {
                nodes::input_t& input = effect.inputs[f.index];
                draw_heading(effect, id, "exposed_value", "Exposed Value", input.tooltip);
                constexpr std::string_view SKIP[] = {"id", "name"};
                changed = draw_names(world, id, input);
                changed = panels::draw_fields(world, reflection::ref_of(input), SKIP) || changed;
                break;
            }
            case kind_e::GROUP:
            {
                nodes::group_t& group = effect.groups[f.index];
                const std::string count = std::to_string(group.nodes.size());
                draw_heading(effect, id, {}, "Group of " + count + (group.nodes.size() == 1 ? " node" : " nodes"), {});
                changed = draw_group(world, group);
                break;
            }
            case kind_e::NONE: break;
            }
            ImGui::PopID();
            if (changed) { effect_edit::edited(world, "Change " + label); }
        }

        // the one selected node, or the group that all of them are; 0: several
        u32 selected_one(std::span<const u32> selected)
        {
            const effect_edit::found_t last = effect_edit::find(selected.back());
            if (selected.size() == 1) { return selected.back(); }
            if (last.kind != kind_e::GROUP) { return 0; }
            const std::vector<u32>& nodes = effect_edit::value().groups[last.index].nodes;
            return selected.size() == nodes.size() + 1 ? selected.back() : 0;
        }
    } // namespace

    void draw(world_t& world, editor_context_t& ctx, asset_handle_t handle)
    {
        const bool open = effect_edit::effect() == handle && effect_edit::sync();
        if (open)
        {
            std::vector<u32> selected;
            for (const u32 id : panels::selected_nodes())
            {
                if (effect_edit::find(id).kind != kind_e::NONE) { selected.push_back(id); }
            }
            if (!selected.empty())
            {
                if (const u32 one = selected_one(selected)) { draw_selected(world, one); }
                else
                {
                    ImGui::TextDisabled("%zu selected", selected.size());
                }
                if (const u32 to = std::exchange(g.show, 0))
                {
                    effect_edit::open(ctx, assets::path_of(handle));
                    panels::show_node(to);
                }
                return;
            }
        }

        particle_effect_t* effect = data_edit::value_of(handle).as<particle_effect_t>();
        if (!effect) { return; }
        const history::target_t target = history::asset_target(get_type_id<data_asset_t>(), handle);
        history::watch(world, target);
        for (const std::string& line : particle_edit::notes(handle, *effect)) { widgets::warning(line); }
        const bool opens = ImGui::Button(icons::label("particles", "Open Graph").c_str());

        const std::string changed = draw_effect(world, *effect);
        if (!changed.empty())
        {
            if (open) { effect_edit::edited(world, changed); }
            else
            {
                data_edit::store(handle);
                history::edited(world, target, changed);
            }
        }
        const u32 to = std::exchange(g.show, 0);
        if (opens || to != 0) { effect_edit::open(ctx, assets::path_of(handle)); }
        if (open && to != 0) { panels::show_node(to); }
    }

    void update(world_t& world)
    {
        if (g.naming == 0 || g.naming_frame == ImGui::GetFrameCount()) { return; }
        // a press elsewhere took its field away
        const u32 id = std::exchange(g.naming, 0);
        if (effect_edit::effect() == g.naming_in && effect_edit::sync()) { effect_edit::rename(world, id, g.name); }
    }

    bool draw_values(world_t& world, data_ref_t<particle_effect_t> of, std::vector<nodes::value_t>& values,
                     const std::function<bool(const nodes::input_t&)>& linked)
    {
        const particle_effect_t* effect = data::get(of);
        if (!effect) { return false; }
        bool changed = false;
        // under a former name too
        const auto drop = [&values](const nodes::input_t& input)
        {
            std::erase_if(
                values, [&input](const nodes::value_t& v)
                { return v.input == input.name || std::ranges::find(input.former, v.input) != input.former.end(); });
        };

        for (const nodes::input_t& input : effect->inputs)
        {
            if (linked && linked(input)) { continue; }
            const nodes::value_t* set = nodes::find(values, input);
            if (set && !set->set.has(nodes::field_of(input.type))) { set = nullptr; }
            const auto draw = [&]
            {
                nodes::value_t v = set ? *set : node_edit::value_of(input);
                if (set) { panels::mark_override(); }
                ImGui::BeginGroup();
                const bool edited = node_edit::draw_value(world, input.name.c_str(), input, v);
                ImGui::EndGroup();
                const bool plot = input.type == nodes::input_e::CURVE || input.type == nodes::input_e::GRADIENT;
                if (!plot) { widgets::field_tooltip(input.tooltip.c_str()); }
                if (!edited) { return; }
                v.input = input.name;
                drop(input);
                nodes::set(values, std::move(v));
                changed = true;
            };
            if (value_row(input.name.c_str(), set != nullptr, "reset", "Reset: the effect's own", draw))
            {
                drop(input);
                changed = true;
            }
        }
        // of another effect, or of a type it no longer has
        for (size_t i = 0; i < values.size(); i++)
        {
            const std::string name = values[i].input;
            const nodes::input_t* known = nodes::input_of(effect->inputs, name);
            if (known && values[i].set.has(nodes::field_of(known->type))) { continue; }
            const auto draw = [&]
            {
                widgets::label_column(name.c_str());
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("Not in the effect");
            };
            ImGui::PushID("unknown");
            const bool removed = value_row(name.c_str(), true, "remove", "Remove", draw);
            ImGui::PopID();
            if (!removed) { continue; }
            values.erase(values.begin() + static_cast<std::ptrdiff_t>(i--));
            changed = true;
        }
        return changed;
    }
} // namespace tau::editor::effect_inspector
