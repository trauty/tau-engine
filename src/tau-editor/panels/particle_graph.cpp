#include "particle_graph.h"

#include "imgui.h"
#include "imgui_internal.h"
#include "tau-editor/commands.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/effect_edit.h"
#include "tau-editor/effect_preview.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/node_canvas.h"
#include "tau-editor/node_edit.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/particle_edit.h"
#include "tau-editor/settings.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/assets/data.h"
#include "tau/hash.h"
#include "tau/nodes/graph.h"
#include "tau/nodes/library.h"
#include "tau/particles/compile.h"
#include "tau/particles/effect.h"
#include "tau/reflection.h"
#include "tau/world.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tau::editor::panels
{
    namespace
    {
        namespace canvas = node_canvas;
        using effect_edit::kind_e;
        using nodes::type_e;

        // in font heights
        constexpr f32 EMITTER_WIDTH = 19.0f;
        constexpr f32 CHILD_WIDTH = 24.0f;
        constexpr f32 VALUE_WIDTH = 15.0f;
        constexpr f32 INPUT_WIDTH = 13.0f;

        constexpr std::string_view EMITTER_TITLE[] = {"name", "at", "id"};
        constexpr std::string_view CHILD_TITLE[] = {"name", "at", "id", "values"};

        // what the search popup adds
        struct choice_t
        {
            kind_e kind = kind_e::NODE;
            // of a node or step
            std::string type;
            nodes::input_e input = nodes::input_e::NUMBER;
        };

        struct state_t
        {
            canvas::canvas_t view;
            // the view is of it
            asset_handle_t effect;
            // changes the effect: runs once the window is drawn
            std::function<void(world_t&)> after;

            node_edit::search_t search;
            std::vector<node_edit::entry_t> entries;
            std::vector<choice_t> choices;
            // where the picked one goes: into a list of an emitter's, else there on the canvas, linked to the pin
            u32 emitter = 0;
            u32 list = 0;
            vec2 at;
            std::optional<canvas::pin_t> end;

            bool open_menu = false;
            u32 menu_node = 0;
            std::optional<canvas::pin_t> menu_pin;
            vec2 menu_at;
            // the pointer in the graph while it is over the canvas
            std::optional<vec2> pointer;
            // the Inspector goes to what is selected
            bool inspect = false;
        };
        state_t g;

        particle_effect_t& effect() { return effect_edit::value(); }

        // --- the search

        void offer(kind_e kind, std::string group, std::string label, std::string tooltip = {}, std::string type = {},
                   nodes::input_e input = {})
        {
            g.entries.push_back({std::move(group), std::move(label), std::move(tooltip)});
            g.choices.push_back({kind, std::move(type), input});
        }

        template <typename F>
        void offer_nodes(kind_e kind, F&& fits)
        {
            std::vector<const nodes::def_t*> found;
            for (const nodes::def_t& d : nodes::library().defs)
            {
                if (fits(d)) { found.push_back(&d); }
            }
            std::ranges::sort(found, {}, [](const nodes::def_t* d) { return std::pair(d->group, d->label); });
            for (const nodes::def_t* d : found) { offer(kind, d->group, d->label, d->tooltip, d->type); }
        }

        bool is_event(const canvas::pin_t& pin)
        {
            using namespace particles::detail;
            return pin.name == hash_string(pin.output ? STARTS : STARTED_BY);
        }

        void search_values(vec2 at, const std::optional<canvas::pin_t>& end = {})
        {
            const bool starts = end && is_event(*end);
            // only a step starts it
            if (starts && !end->output) { return; }
            g.entries.clear();
            g.choices.clear();
            g.emitter = 0;
            g.at = at;
            g.end = end;
            if (!end)
            {
                offer(kind_e::EMITTER, "", "Emitter", "Particles of one kind");
                offer(kind_e::CHILD, "", "Effect", "Another effect, played along");
            }
            else if (starts) { offer(kind_e::EMITTER, "", "Emitter", "Particles that these start"); }
            else if (!end->output) { offer(kind_e::INPUT, "", "Exposed value", "Set by sources and the game"); }
            offer_nodes(kind_e::NODE, [&end](const nodes::def_t& d)
                        { return !d.is_step() && (!end || effect_edit::would_link(d, *end)); });
            if (!end)
            {
                for (const reflection::enumerator_t& e : reflection::type_of<nodes::input_e>()->enumerators)
                {
                    // "VECTOR2": "Vector2"
                    std::string label = e.label;
                    std::transform(label.begin() + 1, label.end(), label.begin() + 1,
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    offer(kind_e::INPUT, "Exposed value", std::move(label), "Set by sources and the game", {},
                          static_cast<nodes::input_e>(e.value));
                }
            }
            g.search.open();
        }

        void search_steps(u32 emitter, u32 list)
        {
            g.entries.clear();
            g.choices.clear();
            g.emitter = emitter;
            g.list = list;
            g.end.reset();
            offer_nodes(kind_e::STEP,
                        [list](const nodes::def_t& d) { return d.is_step() && particles::detail::works_in(d, list); });
            g.search.open();
        }

        void show_new(std::vector<u32> ids)
        {
            g.view.clear_selection();
            // a step's node stays where it is
            for (const u32 id : ids)
            {
                if (effect_edit::find(id).kind != kind_e::STEP) { g.view.raise(id); }
            }
            g.view.selected = std::move(ids);
            g.inspect = true;
        }

        void add(world_t& world, const choice_t& c)
        {
            u32 id = 0;
            switch (c.kind)
            {
            case kind_e::EMITTER: id = effect_edit::add_emitter(world, g.at, g.end); break;
            case kind_e::CHILD: id = effect_edit::add_child(world, g.at); break;
            case kind_e::STEP: id = effect_edit::add_step(world, g.emitter, g.list, c.type); break;
            case kind_e::NODE: id = effect_edit::add_node(world, c.type, g.at, g.end); break;
            case kind_e::INPUT:
                id = g.end ? effect_edit::expose(world, *g.end, g.at) : effect_edit::add_input(world, c.input, g.at);
                break;
            case kind_e::GROUP:
            case kind_e::NONE: break;
            }
            if (id != 0) { show_new({id}); }
        }

        // --- nodes

        void draw_pin(std::string_view name, bool output, type_e type, bool linked)
        {
            if (canvas::pin(hash_string(name), output, node_edit::color_of(type), linked))
            {
                widgets::tooltip(node_edit::label_of(type));
            }
        }

        // an input's row: its own value, or its name alone while a link sets it; true: changed
        template <typename F>
        bool draw_input(u32 id, std::string_view name, const char* label, type_e type, F&& draw)
        {
            const bool linked = effect_edit::link_to(id, name) != nullptr;
            bool changed = false;
            ImGui::PushID(name.data(), name.data() + name.size());
            if (canvas::row(linked ? 1.0f : node_edit::lines_of(type)))
            {
                if (linked) { widgets::label_column(label); }
                else
                {
                    changed = draw();
                }
            }
            ImGui::PopID();
            draw_pin(name, false, type == type_e::ANY ? effect_edit::any_of(id) : type, linked);
            return changed;
        }

        void draw_own_inputs(world_t& world, nodes::node_t& node, const nodes::def_t* def)
        {
            if (!def) { return; }
            for (const nodes::pin_t& p : def->inputs)
            {
                if (!node_edit::has_value(p)) { continue; }
                const bool linked = effect_edit::link_to(node.id, p.member.name) != nullptr;
                if (node.folded)
                {
                    // links end at the title
                    if (linked) { draw_pin(p.member.name, false, p.type, true); }
                    continue;
                }
                const std::string label = node_edit::label_of(p.member.name);
                const auto draw = [&]
                {
                    ImGui::BeginGroup();
                    const bool changed = node_edit::draw_value(world, p, node, true);
                    ImGui::EndGroup();
                    const bool plot = p.type == type_e::CURVE || p.type == type_e::GRADIENT;
                    if (!plot && !p.member.tooltip.empty()) { widgets::field_tooltip(p.member.tooltip.c_str()); }
                    return changed;
                };
                if (draw_input(node.id, p.member.name, label.c_str(), p.type, draw))
                {
                    effect_edit::edited(world, "Change " + def->label);
                }
            }
        }

        bool is_linked(u32 from, std::string_view output)
        {
            return std::ranges::any_of(effect().links,
                                       [&](const nodes::link_t& l) { return l.from == from && l.output == output; });
        }

        void draw_step(world_t& world, nodes::node_t& node, bool starts)
        {
            const nodes::def_t* def = nodes::library().find(node.type);
            const std::string wrong = effect_edit::wrong_of(node.id);
            canvas::begin_part(node.id, {
                                            .label = def ? std::string_view(def->label) : std::string_view(node.type),
                                            .tooltip = def ? std::string_view(def->tooltip) : std::string_view(),
                                            .can_fold = def && !def->inputs.empty(),
                                            .folded = node.folded,
                                            .wrong = wrong,
                                        });
            if (starts)
            {
                using particles::detail::STARTS;
                draw_pin(STARTS, true, type_e::EVENT, is_linked(node.id, STARTS));
            }
            draw_own_inputs(world, node, def);
            canvas::end_part();
        }

        // a struct's fields as rows, with a pin where links set them
        bool draw_settings(world_t& world, u32 id, reflection::ref_t object, std::span<const std::string_view> skip)
        {
            bool changed = false;
            for (const reflection::field_t& field : object.type->fields)
            {
                if (field.hidden || field.type->kind == reflection::kind_e::LIST ||
                    std::ranges::find(skip, field.name) != skip.end())
                {
                    continue;
                }
                const auto draw = [&] { return draw_field(world, object, field); };
                if (object.type->hash == reflection::type_hash<particle_emitter_t>() &&
                    particles::detail::takes_link(field.name))
                {
                    changed = draw_input(id, field.name, field.label, type_e::FLOAT, draw) || changed;
                }
                else if (canvas::row()) { changed = draw() || changed; }
            }
            return changed;
        }

        void draw_started_by(const particle_emitter_t& e)
        {
            using particles::detail::STARTED_BY;
            const nodes::link_t* link = effect_edit::link_to(e.id, STARTED_BY);
            if (canvas::row())
            {
                widgets::label_column("Started By");
                ImGui::AlignTextToFramePadding();
                const std::string from =
                    link ? particle_edit::starter_name(effect(), link->from) : "Its own rate and burst";
                ImGui::TextColored(theme::color_vec(theme::color_e::TEXT_MUTED), "%s", from.c_str());
                widgets::field_tooltip("Link a step of another emitter's Start Others here: these are born where that "
                                       "one's particles hit, end or are");
            }
            draw_pin(STARTED_BY, false, type_e::EVENT, link != nullptr);
        }

        void draw_emitter(world_t& world, particle_emitter_t& e)
        {
            const std::string label = effect_edit::label_of(e.id);
            const std::string wrong = effect_edit::wrong_of(e.id);
            canvas::begin_node(e.id, effect_edit::place_of(e.id), EMITTER_WIDTH,
                               {.icon = "particles",
                                .label = label,
                                .tooltip = "Particles of one kind",
                                .name = &e.name,
                                .can_fold = false,
                                .wrong = wrong});
            draw_started_by(e);
            std::vector<std::string_view> skip = particle_edit::unused_fields(effect(), e);
            skip.insert(skip.end(), std::begin(EMITTER_TITLE), std::end(EMITTER_TITLE));
            if (draw_settings(world, e.id, reflection::ref_of(e), skip))
            {
                effect_edit::edited(world, "Change " + label);
            }

            const auto lists = particles::detail::lists();
            for (u32 l = 0; l < lists.size(); l++)
            {
                ImGui::PushID(static_cast<i32>(l));
                if (canvas::row(1.4f))
                {
                    const ImVec2 at = ImGui::GetCursorScreenPos();
                    const f32 right = at.x + ImGui::GetContentRegionAvail().x;
                    const f32 line = std::round(at.y + theme::space(theme::space_e::XS));
                    ImGui::GetWindowDrawList()->AddLine({at.x, line}, {right, line},
                                                        theme::color(theme::color_e::BORDER_ELEVATED));
                    ImGui::SetCursorScreenPos({at.x, at.y + 0.3f * ImGui::GetFrameHeight()});
                    ImGui::AlignTextToFramePadding();
                    ImFont* heading = theme::heading_font();
                    if (heading) { ImGui::PushFont(heading, 0.0f); }
                    ImGui::TextColored(theme::color_vec(theme::color_e::TEXT_MUTED), "%s", lists[l].name);
                    if (heading) { ImGui::PopFont(); }
                    const reflection::field_t* field = nullptr;
                    for (const reflection::field_t& f : reflection::type_of<particle_emitter_t>()->fields)
                    {
                        if (f.label == std::string_view(lists[l].name)) { field = &f; }
                    }
                    if (field) { widgets::field_tooltip(reflection::tooltip_of(*field)); }
                    ImGui::SameLine();
                    ImGui::SetCursorScreenPos({right - ImGui::GetFrameHeight(), ImGui::GetCursorScreenPos().y});
                    if (widgets::icon_button("##add", "add", "Add a step")) { search_steps(e.id, l); }
                }
                canvas::begin_list(l);
                const bool starts = lists[l].steps == &particle_emitter_t::start_others;
                for (nodes::node_t& step : e.*lists[l].steps) { draw_step(world, step, starts); }
                canvas::end_list();
                ImGui::PopID();
            }
            canvas::end_node();
        }

        void draw_child(world_t& world, particle_child_t& c)
        {
            const std::string label = effect_edit::label_of(c.id);
            const std::string wrong = effect_edit::wrong_of(c.id);
            canvas::begin_node(c.id, effect_edit::place_of(c.id), CHILD_WIDTH,
                               {.icon = "particles",
                                .label = label,
                                .tooltip = "Another effect, played along",
                                .name = &c.name,
                                .can_fold = false,
                                .wrong = wrong});
            bool changed = draw_settings(world, c.id, reflection::ref_of(c), CHILD_TITLE);
            const particle_effect_t* played = data::get(c.effect);
            for (const nodes::input_t& input : played ? std::span(played->inputs) : std::span<const nodes::input_t>())
            {
                const nodes::value_t* set = nodes::find(c.values, input);
                if (set && !set->set.has(nodes::field_of(input.type))) { set = nullptr; }
                const auto draw = [&]
                {
                    nodes::value_t v = set ? *set : node_edit::value_of(input);
                    if (set) { mark_override(); }
                    ImGui::BeginGroup();
                    const bool edited = node_edit::draw_value(world, input.name.c_str(), input, v, true);
                    ImGui::EndGroup();
                    if (!input.tooltip.empty()) { widgets::field_tooltip(input.tooltip.c_str()); }
                    if (edited) { nodes::set(c.values, std::move(v)); }
                    return edited;
                };
                changed = draw_input(c.id, input.name, input.name.c_str(), nodes::type_of(input.type), draw) || changed;
            }
            if (changed) { effect_edit::edited(world, "Change " + label); }
            canvas::end_node();
        }

        void draw_value_node(world_t& world, nodes::node_t& node)
        {
            const nodes::def_t* def = nodes::library().find(node.type);
            const std::string wrong = effect_edit::wrong_of(node.id);
            canvas::begin_node(node.id, effect_edit::place_of(node.id), VALUE_WIDTH,
                               {.label = def ? std::string_view(def->label) : std::string_view(node.type),
                                .tooltip = def ? std::string_view(def->tooltip) : std::string_view(),
                                .can_fold = def && def->inputs.size() + def->outputs.size() > 1,
                                .folded = node.folded,
                                .wrong = wrong});
            if (def)
            {
                // a single one is the title's
                const bool alone = def->outputs.size() == 1;
                for (const nodes::pin_t& p : def->outputs)
                {
                    const std::string& name = p.member.name;
                    const bool linked = is_linked(node.id, name);
                    if (node.folded && !alone && !linked) { continue; }
                    if (!alone && !node.folded && canvas::row())
                    {
                        const std::string label = node_edit::label_of(name);
                        const f32 width = ImGui::CalcTextSize(label.c_str()).x;
                        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - width);
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextColored(theme::color_vec(theme::color_e::TEXT_SECONDARY), "%s", label.c_str());
                    }
                    draw_pin(name, true, effect_edit::type_of(node.id, name), linked);
                }
            }
            draw_own_inputs(world, node, def);
            canvas::end_node();
        }

        void draw_exposed(world_t& world, nodes::input_t& input)
        {
            const std::string label = effect_edit::label_of(input.id);
            const std::string wrong = effect_edit::wrong_of(input.id);
            canvas::begin_node(input.id, effect_edit::place_of(input.id), INPUT_WIDTH,
                               {.icon = "exposed_value",
                                .label = label,
                                .tooltip = input.tooltip.empty() ? "Set by sources and the game" : input.tooltip,
                                .name = &input.name,
                                .can_fold = false,
                                .wrong = wrong});
            const bool linked =
                std::ranges::find(effect().links, input.id, &nodes::link_t::from) != effect().links.end();
            const type_e type = nodes::type_of(input.type);
            draw_pin(nodes::RESULT, true, type, linked);

            bool changed = false;
            const reflection::ref_t object = reflection::ref_of(input);
            for (const reflection::field_t& field : object.type->fields)
            {
                if (field.name == "type" && canvas::row()) { changed = draw_field(world, object, field) || changed; }
            }
            if (canvas::row(node_edit::lines_of(type)))
            {
                changed = node_edit::draw_value(world, "Value", input, input, true) || changed;
            }
            if (changed) { effect_edit::edited(world, "Change " + label); }
            canvas::end_node();
        }

        void draw_groups()
        {
            for (const nodes::group_t& group : effect().groups)
            {
                const std::string label = effect_edit::label_of(group.id);
                canvas::group(group.id, {.label = label,
                                         .name = &group.name,
                                         .comment = group.comment,
                                         .color = node_edit::color_of(group.tint),
                                         .nodes = group.nodes});
            }
        }

        void draw_nodes(world_t& world)
        {
            struct drawn_t
            {
                u64 order = 0;
                kind_e kind = kind_e::NONE;
                u32 index = 0;
            };
            std::vector<drawn_t> nodes;
            const auto gather = [&nodes](kind_e kind, const auto& list)
            {
                for (u32 i = 0; i < list.size(); i++) { nodes.push_back({order_of(g.view, list[i].id), kind, i}); }
            };
            particle_effect_t& e = effect();
            gather(kind_e::EMITTER, e.emitters);
            gather(kind_e::CHILD, e.effects);
            gather(kind_e::NODE, e.nodes);
            gather(kind_e::INPUT, e.inputs);
            // the last pressed one on top
            std::ranges::stable_sort(nodes, {}, &drawn_t::order);
            for (const drawn_t& n : nodes)
            {
                switch (n.kind)
                {
                case kind_e::EMITTER: draw_emitter(world, e.emitters[n.index]); break;
                case kind_e::CHILD: draw_child(world, e.effects[n.index]); break;
                case kind_e::NODE: draw_value_node(world, e.nodes[n.index]); break;
                case kind_e::INPUT: draw_exposed(world, e.inputs[n.index]); break;
                case kind_e::STEP:
                case kind_e::GROUP:
                case kind_e::NONE: break;
                }
            }
            for (const nodes::link_t& l : e.links)
            {
                canvas::link(effect_edit::shown_link(l), node_edit::color_of(effect_edit::type_of(l.from, l.output)));
            }
        }

        // --- what the mouse did

        void take_events(const canvas::events_t& e)
        {
            if (e.moved)
            {
                g.after = [by = *e.moved, into = e.into](world_t& world)
                { effect_edit::move(world, g.view.selected, by, into); };
            }
            if (e.linked || e.unlinked)
            {
                g.after = [on = e.linked, off = e.unlinked](world_t& world) { effect_edit::link(world, on, off); };
            }
            if (e.placed)
            {
                g.after = [to = *e.placed, part = e.part](world_t& world) { effect_edit::move_step(world, part, to); };
            }
            if (e.folded)
            {
                g.after = [id = e.node, folded = *e.folded](world_t& world) { effect_edit::fold(world, id, folded); };
            }
            if (e.renamed)
            {
                g.after = [id = e.node, name = *e.renamed](world_t& world) { effect_edit::rename(world, id, name); };
            }
            if (e.loose) { search_values(e.at, e.loose); }
            g.inspect = g.inspect || e.picked;
            if (e.menu)
            {
                g.open_menu = true;
                g.menu_node = e.menu_node;
                g.menu_pin = e.menu_pin;
                g.menu_at = e.at;
            }
        }

        void pin_menu(const canvas::pin_t& pin)
        {
            const bool linked = std::ranges::any_of(effect().links,
                                                    [&pin](const nodes::link_t& l)
                                                    {
                                                        const canvas::link_t shown = effect_edit::shown_link(l);
                                                        return (pin.output ? shown.from : shown.to) == pin;
                                                    });
            if (ImGui::MenuItem("Unlink", nullptr, false, linked))
            {
                g.after = [pin](world_t& world)
                {
                    std::vector<canvas::pin_t> links;
                    for (const nodes::link_t& l : effect().links)
                    {
                        const canvas::link_t shown = effect_edit::shown_link(l);
                        if ((pin.output ? shown.from : shown.to) == pin) { links.push_back(shown.to); }
                    }
                    effect_edit::remove(world, {}, links);
                };
            }
            if (!pin.output && !is_event(pin))
            {
                if (ImGui::MenuItem("Expose"))
                {
                    // beside its row
                    const auto rect = g.view.rects.find(pin.node);
                    const f32 left = rect != g.view.rects.end() ? rect->second.min.x : g.menu_at.x;
                    const vec2 at = {left - 260.0f, g.menu_at.y};
                    g.after = [pin, at](world_t& world)
                    {
                        if (const u32 id = effect_edit::expose(world, pin, at)) { show_new({id}); }
                    };
                }
                if (ImGui::MenuItem("Reset"))
                {
                    g.after = [pin](world_t& world) { effect_edit::reset_value(world, pin); };
                }
            }
            ImGui::Separator();
        }

        void draw_menu(const editor_context_t& ctx)
        {
            using commands::command_e;
            if (std::exchange(g.open_menu, false)) { ImGui::OpenPopup("##menu"); }
            if (!ImGui::BeginPopup("##menu")) { return; }
            if (g.menu_pin && effect_edit::find(g.menu_pin->node).kind != kind_e::NONE) { pin_menu(*g.menu_pin); }

            const effect_edit::found_t f = effect_edit::find(g.menu_node);
            if (f.kind == kind_e::NONE)
            {
                if (ImGui::MenuItem(icons::label("add", "Add ...").c_str())) { search_values(g.menu_at); }
                commands::menu_item(ctx, command_e::PASTE_NODES);
                ImGui::Separator();
                commands::menu_item(ctx, command_e::SELECT_ALL_NODES);
                commands::menu_item(ctx, command_e::FRAME_NODES, "Show All");
                commands::menu_item(ctx, command_e::ARRANGE_NODES);
            }
            else
            {
                if (nodes::node_t* node = effect_edit::node_of(g.menu_node))
                {
                    if (ImGui::MenuItem(node->folded ? "Unfold" : "Fold"))
                    {
                        g.after = [id = node->id, folded = !node->folded](world_t& world)
                        { effect_edit::fold(world, id, folded); };
                    }
                }
                else
                {
                    commands::menu_item(ctx, command_e::RENAME_NODE);
                }
                if (f.kind != kind_e::GROUP) { commands::menu_item(ctx, command_e::GROUP_NODES); }
                if (effect_edit::is_grouped(f.kind == kind_e::STEP ? 0 : g.menu_node))
                {
                    commands::menu_item(ctx, command_e::UNGROUP_NODES);
                }
                ImGui::Separator();
                commands::menu_item(ctx, command_e::DUPLICATE_NODES);
                commands::menu_item(ctx, command_e::CUT_NODES);
                commands::menu_item(ctx, command_e::COPY_NODES);
                commands::menu_item(ctx, command_e::PASTE_NODES);
                ImGui::Separator();
                commands::menu_item(ctx, command_e::DELETE_NODES);
            }
            ImGui::EndPopup();
        }

        // --- the window

        vec2 middle()
        {
            // the canvas is there once it was drawn
            return g.pointer.value_or(vec2{g.view.corner.x + 160.0f, g.view.corner.y + 120.0f});
        }

        void draw_problems()
        {
            const std::vector<nodes::issue_t>& issues = particle_edit::check(effect_edit::effect(), effect());
            if (issues.empty()) { return; }
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::WARNING_TEXT));
            const std::string label = std::to_string(issues.size()) + (issues.size() == 1 ? " problem" : " problems");
            if (ImGui::Button(icons::label("console.warning", label).c_str())) { show_node(issues.front().node); }
            ImGui::PopStyleColor();
            if (ImGui::IsItemHovered())
            {
                std::string text;
                for (const nodes::issue_t& i : issues)
                {
                    const std::string place = particles::detail::place_of(effect(), i.node, nodes::library());
                    text += (text.empty() ? "" : "\n") + (place.empty() ? i.text : place + ": " + i.text);
                }
                ImGui::SetTooltip("%s", text.c_str());
            }
        }

        void draw_bar(const editor_context_t& ctx)
        {
            using commands::command_e;
            commands::icon_button(ctx, command_e::ADD_NODE);
            ImGui::SameLine();
            commands::icon_button(ctx, command_e::FRAME_NODES);
            ImGui::SameLine();
            commands::icon_button(ctx, command_e::ARRANGE_NODES);
            ImGui::SameLine();
            commands::icon_button(ctx, command_e::EFFECT_PREVIEW);
            ImGui::SameLine();
            const std::string percent =
                std::to_string(static_cast<i32>(std::lround(canvas::zoom_of(g.view.zoom_step) * 100.0f))) + "%";
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", percent.c_str());

            draw_problems();
            if (particle_edit::is_building())
            {
                ImGui::SameLine();
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("Building ...");
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("Until then it plays as it last did"); }
            }
        }

        // ids that went with an undo or an edit elsewhere
        void drop_gone()
        {
            const auto gone = [](u32 id) { return effect_edit::find(id).kind == kind_e::NONE; };
            std::erase_if(g.view.selected, gone);
            std::erase_if(g.view.selected_links, [&gone](const canvas::pin_t& p) { return gone(p.node); });
        }

        void draw_view(world_t& world, const editor_context_t& ctx)
        {
            if (g.effect != effect_edit::effect())
            {
                g.effect = effect_edit::effect();
                g.view.reset();
            }
            drop_gone();
            if (effect_edit::needs_places() && g.view.measured)
            {
                effect_edit::show_arranged(g.view);
                g.view.reset();
            }
            effect_edit::watch(world);
            draw_bar(ctx);
            g.view.covered = effect_preview::covered();
            canvas::begin(g.view, "##canvas");
            g.pointer.reset();
            if (ImGui::IsWindowHovered()) { g.pointer = canvas::to_graph(ImGui::GetMousePos()); }
            draw_groups();
            draw_nodes(world);
            take_events(canvas::end());
            effect_preview::draw(g.effect, ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
            draw_menu(ctx);
            if (const std::optional<size_t> picked = g.search.draw("##search", g.entries))
            {
                g.after = [choice = g.choices[*picked]](world_t& w) { add(w, choice); };
            }
        }

        void set_command(commands::command_e command, const char* id, const char* label, const char* icon,
                         keymap::keys_t keys, bool (*enabled)(const editor_context_t&),
                         void (*run)(world_t&, editor_context_t&, const commands::request_t&))
        {
            commands::set(command, {.id = id,
                                    .label = label,
                                    .icon = icon,
                                    .keys = keys,
                                    .scope = commands::scope_e::NODE_GRAPH,
                                    .enabled = enabled,
                                    .run = run});
        }

        bool shown() { return effect_edit::is_open() && g.effect.is_valid() && g.effect == effect_edit::effect(); }
    } // namespace

    void init_particle_graph()
    {
        using commands::command_e;
        using commands::request_t;
        g.view.fits = &effect_edit::fits;
        g.view.refuses = &effect_edit::refuses;
        g.view.takes = &effect_edit::takes;

        constexpr auto OPEN = [](const editor_context_t&) { return shown(); };
        constexpr auto SOME = [](const editor_context_t&) { return shown() && !g.view.selected.empty(); };
        set_command(command_e::ADD_NODE, "add_node", "Add Node", "add", {ImGuiKey_Space}, OPEN,
                    [](world_t&, editor_context_t&, const request_t&)
                    {
                        if (effect_edit::sync()) { search_values(middle()); }
                    });
        set_command(
            command_e::DELETE_NODES, "delete_nodes", "Delete", nullptr, {ImGuiKey_Delete}, [](const editor_context_t&)
            { return shown() && (!g.view.selected.empty() || !g.view.selected_links.empty()); },
            [](world_t& world, editor_context_t&, const request_t&)
            {
                if (effect_edit::sync()) { effect_edit::remove(world, g.view.selected, g.view.selected_links); }
                g.view.clear_selection();
            });
        set_command(command_e::DUPLICATE_NODES, "duplicate_nodes", "Duplicate", nullptr, {ImGuiMod_Ctrl | ImGuiKey_D},
                    SOME,
                    [](world_t& world, editor_context_t&, const request_t&)
                    {
                        if (!effect_edit::sync()) { return; }
                        show_new(effect_edit::duplicate(world, g.view.selected));
                    });
        set_command(command_e::COPY_NODES, "copy_nodes", "Copy", nullptr, {ImGuiMod_Ctrl | ImGuiKey_C}, SOME,
                    [](world_t&, editor_context_t&, const request_t&)
                    {
                        if (effect_edit::sync()) { effect_edit::copy(g.view.selected); }
                    });
        set_command(command_e::CUT_NODES, "cut_nodes", "Cut", nullptr, {ImGuiMod_Ctrl | ImGuiKey_X}, SOME,
                    [](world_t& world, editor_context_t&, const request_t&)
                    {
                        if (!effect_edit::sync()) { return; }
                        effect_edit::copy(g.view.selected);
                        effect_edit::remove(world, g.view.selected, {});
                        g.view.clear_selection();
                    });
        set_command(
            command_e::PASTE_NODES, "paste_nodes", "Paste", nullptr, {ImGuiMod_Ctrl | ImGuiKey_V},
            [](const editor_context_t&) { return shown() && effect_edit::can_paste(); },
            [](world_t& world, editor_context_t&, const request_t&)
            {
                if (!effect_edit::sync()) { return; }
                std::vector<u32> made = effect_edit::paste(world, middle(), g.view.selected);
                if (!made.empty()) { show_new(std::move(made)); }
            });
        set_command(command_e::SELECT_ALL_NODES, "select_all_nodes", "Select All", nullptr,
                    {ImGuiMod_Ctrl | ImGuiKey_A}, OPEN,
                    [](world_t&, editor_context_t&, const request_t&)
                    {
                        g.view.clear_selection();
                        for (const auto& [id, rect] : g.view.rects)
                        {
                            const bool node = rect.kind == canvas::canvas_t::rect_e::NODE;
                            if (node) { g.view.selected.push_back(id); }
                        }
                        if (!effect_edit::sync()) { return; }
                        for (const nodes::group_t& group : effect().groups) { g.view.selected.push_back(group.id); }
                        g.inspect = true;
                    });
        set_command(command_e::RENAME_NODE, "rename_node", "Rename", nullptr, {ImGuiKey_F2}, SOME,
                    [](world_t&, editor_context_t&, const request_t&)
                    {
                        if (!effect_edit::sync() || g.view.selected.empty()) { return; }
                        const u32 id = g.view.selected.back();
                        if (const std::string* name = effect_edit::name_of(id)) { g.view.rename(id, *name); }
                    });
        set_command(command_e::FRAME_NODES, "frame_nodes", "Frame", "fit", {ImGuiKey_F}, OPEN,
                    [](world_t&, editor_context_t&, const request_t&) { g.view.show_selected(); });
        set_command(command_e::ARRANGE_NODES, "arrange_nodes", "Arrange", "arrange", {}, OPEN,
                    [](world_t& world, editor_context_t&, const request_t&)
                    {
                        if (!effect_edit::sync() || !g.view.measured) { return; }
                        effect_edit::arrange(world, g.view);
                        // their rects come with the next frame
                        const std::vector<u32> selected = g.view.selected;
                        g.view.reset();
                        g.view.selected = selected;
                    });
        set_command(command_e::GROUP_NODES, "group_nodes", "Group", nullptr, {ImGuiMod_Ctrl | ImGuiKey_G}, SOME,
                    [](world_t& world, editor_context_t&, const request_t&)
                    {
                        if (!effect_edit::sync()) { return; }
                        const u32 id = effect_edit::group(world, g.view.selected);
                        if (id == 0) { return; }
                        std::vector<u32> ids = effect().groups.back().nodes;
                        ids.push_back(id);
                        show_new(std::move(ids));
                        g.view.rename(id, "");
                    });
        set_command(
            command_e::UNGROUP_NODES, "ungroup_nodes", "Ungroup", nullptr,
            {ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_G}, [](const editor_context_t&)
            { return shown() && std::ranges::any_of(g.view.selected, &effect_edit::is_grouped); },
            [](world_t& world, editor_context_t&, const request_t&)
            {
                if (effect_edit::sync()) { effect_edit::ungroup(world, g.view.selected); }
            });
        commands::set(command_e::EFFECT_PREVIEW,
                      {.id = "effect_preview",
                       .label = "Preview",
                       .icon = "preview",
                       .keys = {ImGuiKey_P},
                       .scope = commands::scope_e::NODE_GRAPH,
                       .enabled = OPEN,
                       .checked = [](const editor_context_t&, u32) { return effect_preview::options().shown; },
                       .run =
                           [](world_t&, editor_context_t&, const request_t&)
                       {
                           effect_preview::options_t options = effect_preview::options();
                           options.shown = !options.shown;
                           effect_preview::set_options(options);
                           settings::save();
                       }});
        set_command(command_e::DESELECT_NODES, "deselect_nodes", "Deselect", nullptr, {ImGuiKey_Escape}, OPEN,
                    [](world_t&, editor_context_t&, const request_t&)
                    {
                        if (!g.view.cancel_drag()) { g.view.clear_selection(); }
                    });
    }

    void draw_particle_graph(world_t& world, editor_context_t& ctx)
    {
        if (!effect_edit::is_open()) { return; }
        const asset_handle_t handle = effect_edit::effect();
        const std::string title =
            (handle.is_valid() ? std::string(widgets::asset_file_name(assets::path_of(handle))) : "Particle Graph") +
            (widgets::asset_unsaved(handle) ? "*" : "") + "###Particle Graph";
        // beside the scene view at first
        if (const ImGuiWindow* scene = ImGui::FindWindowByName("Scene Viewport"); scene && scene->DockId != 0)
        {
            ImGui::SetNextWindowDockID(scene->DockId, ImGuiCond_FirstUseEver);
        }
        bool open = true;
        if (ImGui::Begin(title.c_str(), &open, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse))
        {
            if (!effect_edit::sync()) { ImGui::TextDisabled(handle.is_valid() ? "Not loaded" : "Cooking ..."); }
            else
            {
                draw_view(world, ctx);
            }
            if (ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows))
            {
                commands::set_focus(commands::scope_e::NODE_GRAPH);
            }
        }
        ImGui::End();
        if (g.after)
        {
            const auto after = std::exchange(g.after, nullptr);
            if (effect_edit::sync()) { after(world); }
        }
        if (std::exchange(g.inspect, false) && handle.is_valid())
        {
            ctx.selection.clear();
            ctx.inspected_asset = assets::path_of(handle);
        }
        if (!open) { effect_edit::close(); }
    }

    std::span<const u32> selected_nodes() { return g.view.selected; }

    void show_node(u32 id)
    {
        g.view.select(id);
        g.view.show_selected();
        g.inspect = true;
    }
} // namespace tau::editor::panels
