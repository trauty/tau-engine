#include "ui_edit.h"

#include "imgui.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/commands.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/editor_context.h"
#include "tau-editor/events.h"
#include "tau-editor/history.h"
#include "tau-editor/icons.h"
#include "tau-editor/panels/inspector.h"
#include "tau-editor/theme.h"
#include "tau-editor/widgets.h"
#include "tau/assets/data.h"
#include "tau/assets/font.h"
#include "tau/assets/texture.h"
#include "tau/components/ui.h"
#include "tau/entity.h"
#include "tau/world.h"

#include <algorithm>
#include <array>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tau::editor::ui_edit
{
    namespace
    {
        using namespace ui;
        using namespace ui::detail;

        // as the engine: a document that holds itself ends here
        constexpr u32 MAX_NESTED = 16;

        struct state_t
        {
            asset_handle_t handle;
            // new, its first cook still queued: loaded once it lands
            std::string waiting;

            shown_t shown;
            vec2 output = {1920.0f, 1080.0f};
            u8 states = 0;

            std::vector<entry_t> entries;
            std::vector<u32> entry_of;
            // what they were made from
            u32 builds = 0;
            const void* value = nullptr;

            // the way from the root, and where it leads
            bool on_document = true;
            std::vector<u32> steps;
            u32 selected = NONE;

            std::optional<element_t> copied;

            // show_way(): on its way out
            bool going = false;
            // the frame its values last moved in
            int moved_in = -1;
        };

        state_t g;

        ui_document_t* value() { return data_edit::value_of(g.handle).as<ui_document_t>(); }

        history::target_t target() { return history::asset_target(get_type_id<data_asset_t>(), g.handle); }

        // --- the entries

        struct maker_t
        {
            struct inside_t
            {
                u32 host = NONE;
                // names in the host's document go on from here
                std::string names;
                // in a list's item there
                bool item = false;
                // of the document's own names: equal ones clash within it
                u32 scope = 0;
            };

            // the first in shown.nodes by its parent and step
            std::unordered_map<u64, u32> nodes;
            std::unordered_set<u64> names;

            static u64 pair(u32 a, u32 b) { return u64(a) << 32 | b; }

            void add(const element_t& element, u32 parent, u32 node, u32 step, const inside_t& in, u32 depth)
            {
                const element_t* chain[MAX_NESTED];
                u32 count = 0;
                for (const element_t* at = &element; at && depth + count < MAX_NESTED;)
                {
                    chain[count++] = at;
                    const ui_document_t* inner = data::get(at->document);
                    at = inner ? &inner->root : nullptr;
                }
                if (count == 0) { return; }

                const u32 index = static_cast<u32>(g.entries.size());
                std::string path;
                {
                    entry_t& e = g.entries.emplace_back();
                    e.parent = parent;
                    e.depth = parent != NONE ? g.entries[parent].depth + 1 : 0;
                    e.step = step;
                    e.element = &element;
                    e.host = in.host;
                    e.node = node;
                    if (in.host != NONE && !in.item && !element.name.empty()) { e.path = in.names + element.name; }
                    path = e.path;
                    const u64 own = element.name.empty() ? u64(step) << 32 : hash_string(element.name);
                    e.key =
                        ((parent != NONE ? g.entries[parent].key : 1469598103934665603ull) ^ own) * 1099511628211ull;
                    e.clash = in.host == NONE && !element.name.empty() &&
                              !names.insert(pair(in.scope, hash_string(element.name))).second;
                }

                const content_t* content = node != NONE ? &g.shown.nodes[node].content : nullptr;
                bool repeats = content && content->control != control_e::CHOICE && has<&content_t::items>(*content);
                for (u32 i = count; i-- > 0;)
                {
                    inside_t below = in;
                    if (i > 0 && in.host == NONE) { below = {.host = index}; }
                    else if (i > 0 && !path.empty()) { below.names = path + "/"; }
                    for (u32 place = 0; place < chain[i]->children.size(); place++)
                    {
                        const u32 way = child_step(i, place);
                        const auto at = node != NONE ? nodes.find(pair(node, way)) : nodes.end();
                        inside_t child = below;
                        // its first child stands for every item
                        if (std::exchange(repeats, false))
                        {
                            child.item = child.host != NONE;
                            child.scope = index + 1;
                        }
                        add(chain[i]->children[place], index, at != nodes.end() ? at->second : NONE, way, child,
                            depth + count);
                    }
                }
                g.entries[index].end = static_cast<u32>(g.entries.size());
            }
        };

        void find_selected()
        {
            g.selected = NONE;
            if (g.on_document || g.entries.empty()) { return; }
            g.selected = 0;
            for (size_t i = 0; i < g.steps.size(); i++)
            {
                u32 next = NONE;
                for (u32 c = g.selected + 1; c < g.entries[g.selected].end; c = g.entries[c].end)
                {
                    if (g.entries[c].step == g.steps[i]) { next = c; }
                }
                if (next == NONE)
                {
                    // gone: what held it
                    g.steps.resize(i);
                    return;
                }
                g.selected = next;
            }
        }

        void make_entries(const ui_document_t& document)
        {
            maker_t m;
            const std::vector<node_t>& nodes = g.shown.nodes;
            for (u32 i = 1; i < nodes.size(); i++)
            {
                m.nodes.try_emplace(maker_t::pair(nodes[i].parent, nodes[i].step), i);
            }
            g.entries.clear();
            m.add(document.root, NONE, nodes.empty() ? NONE : 0, 0, {}, 0);

            std::unordered_map<u64, u32> ways;
            for (u32 i = 1; i < g.entries.size(); i++)
            {
                ways.emplace(maker_t::pair(g.entries[i].parent, g.entries[i].step), i);
            }
            g.entry_of.assign(nodes.size(), 0);
            for (u32 i = 1; i < nodes.size(); i++)
            {
                const auto way = ways.find(maker_t::pair(g.entry_of[nodes[i].parent], nodes[i].step));
                g.entry_of[i] = way != ways.end() ? way->second : g.entry_of[nodes[i].parent];
            }
            find_selected();
        }

        // it, or the one it lies in: a control
        u32 control_node(u32 entry)
        {
            const u32 node = entry < g.entries.size() ? g.entries[entry].node : NONE;
            const u32 control = node != NONE ? g.shown.nodes[node].control : NONE;
            return control != NONE ? control : NONE;
        }

        // an open list where the selected element lies in one or its choice is on, the selected control's states
        void force_states()
        {
            shown_t& s = g.shown;
            if (s.nodes.empty() || g.selected >= g.entries.size()) { return; }
            const u32 control = control_node(g.selected);
            const u32 key = control != NONE && g.states != 0 ? s.controls[control].key : 0;
            if (s.forced != key || (key != 0 && s.forced_states != g.states))
            {
                s.forced = key;
                s.forced_states = g.states;
                s.recheck = true;
            }

            u32 open = 0;
            if (key != 0 && (g.states & ON) != 0 &&
                s.nodes[s.controls[control].node].content.control == control_e::CHOICE)
            {
                open = key;
            }
            for (u32 node = g.entries[g.selected].node; node != NONE; node = s.nodes[node].parent)
            {
                if (s.nodes[node].content.control != control_e::LIST) { continue; }
                const u32 choice = s.nodes[s.nodes[node].parent].control;
                if (choice != NONE) { open = s.controls[choice].key; }
            }
            if (s.open == open) { return; }
            s.open = open;
            s.recheck = true;
            s.dirty |= LAYOUT;
        }

        void drop_made()
        {
            const data_ref_t<ui_document_t> document = g.shown.document;
            g.shown = {};
            g.shown.document = document;
            g.entries.clear();
            g.entry_of.clear();
            g.selected = NONE;
            g.value = nullptr;
        }

        // --- changes

        std::vector<u32> places_of(u32 entry)
        {
            std::vector<u32> places;
            for (u32 e = entry; g.entries[e].parent != NONE; e = g.entries[e].parent)
            {
                places.push_back(g.entries[e].step);
            }
            std::ranges::reverse(places);
            return places;
        }

        // of the document's own
        element_t* element_at(ui_document_t& document, std::span<const u32> places)
        {
            element_t* at = &document.root;
            for (const u32 place : places)
            {
                if (place >= at->children.size()) { return nullptr; }
                at = &at->children[place];
            }
            return at;
        }

        template <typename F>
        void change(world_t& world, std::string_view label, F&& fn)
        {
            ui_document_t* document = value();
            if (!document) { return; }
            const history::target_t t = target();
            history::begin(world, label, {&t, 1});
            fn(*document);
            data_edit::store(g.handle);
            history::end(world);
        }

        void select_steps(std::vector<u32> steps)
        {
            g.on_document = false;
            g.steps = std::move(steps);
            g.states = 0;
        }

        // the inspector shows it, no entity
        void inspect(editor_context_t& ctx)
        {
            ctx.selection.clear();
            ctx.inspected_asset = assets::path_of(g.handle);
        }

        bool is_leaf(u32 entry)
        {
            const entry_t& e = g.entries[entry];
            if (!e.element->children.empty() || e.parent == NONE || e.node == NONE) { return false; }
            const content_t& c = g.shown.nodes[e.node].content;
            return !c.text.empty() || c.image || c.control != control_e::NONE || e.element->document;
        }

        void gather_names(const element_t& element, std::unordered_set<std::string>& names)
        {
            if (!element.name.empty()) { names.insert(element.name); }
            for (const element_t& child : element.children) { gather_names(child, names); }
        }

        // "play" is there: "play_2"
        void rename_taken(element_t& element, std::unordered_set<std::string>& names)
        {
            if (!element.name.empty() && !names.insert(element.name).second)
            {
                const std::string base = element.name;
                for (u32 n = 2; !names.insert(element.name = base + "_" + std::to_string(n)).second; n++) {}
            }
            for (element_t& child : element.children) { rename_taken(child, names); }
        }

        void insert(world_t& world, editor_context_t& ctx, std::string_view label, element_t element, const place_t& at)
        {
            if (at.parent >= g.entries.size() || !is_own(at.parent)) { return; }
            std::vector<u32> places = places_of(at.parent);
            change(world, label,
                   [&](ui_document_t& document)
                   {
                       element_t* parent = element_at(document, places);
                       if (!parent) { return; }
                       std::unordered_set<std::string> names;
                       gather_names(document.root, names);
                       rename_taken(element, names);
                       const u32 index = std::min(at.index, static_cast<u32>(parent->children.size()));
                       parent->children.insert(parent->children.begin() + index, std::move(element));
                       places.push_back(index);
                   });
            select_steps(std::move(places));
            inspect(ctx);
        }

        stack_e stack_of(u32 entry)
        {
            const u32 node = g.entries[entry].node;
            return node != NONE ? g.shown.nodes[node].style.layout.stack : stack_e::COLUMN;
        }

        // --- new ones: plain, but seen

        constexpr vec4 DARK = {0.0f, 0.0f, 0.0f, 0.6f};
        constexpr vec4 BRIGHT = {1.0f, 1.0f, 1.0f, 0.8f};

        element_t box(vec2 size, vec4 color, f32 radius)
        {
            element_t e;
            if (size.x > 0.0f) { put<&layout_style_t::width>(e.own.layout, px(size.x)); }
            if (size.y > 0.0f) { put<&layout_style_t::height>(e.own.layout, px(size.y)); }
            put<&box_style_t::color>(e.own.box, color);
            put<&box_style_t::radii>(e.own.box, {radius, radius, radius, radius});
            return e;
        }

        element_t stack(stack_e kind)
        {
            element_t e;
            put<&layout_style_t::stack>(e.own.layout, kind);
            put<&layout_style_t::gap>(e.own.layout, 8.0f);
            put<&layout_style_t::padding>(e.own.layout, {8.0f, 8.0f, 8.0f, 8.0f});
            return e;
        }

        element_t text(const char* what)
        {
            element_t e;
            put<&content_t::text>(e.content, what);
            return e;
        }

        // a text on a box, as wide as it needs
        element_t labelled(const char* what, control_e control)
        {
            element_t e = box({}, DARK, 8.0f);
            put<&layout_style_t::padding>(e.own.layout, {16.0f, 8.0f, 16.0f, 8.0f});
            put<&content_t::text>(e.content, what);
            put<&content_t::control>(e.content, control);
            return e;
        }

        const std::vector<std::string> ITEMS = {"First", "Second", "Third"};

        element_t make(preset_e preset)
        {
            switch (preset)
            {
            case preset_e::BOX: return box({200.0f, 100.0f}, DARK, 8.0f);
            case preset_e::COLUMN: return stack(stack_e::COLUMN);
            case preset_e::ROW: return stack(stack_e::ROW);
            case preset_e::OVERLAY:
            {
                element_t e = stack(stack_e::OVERLAY);
                put<&layout_style_t::width>(e.own.layout, px(200.0f));
                put<&layout_style_t::height>(e.own.layout, px(200.0f));
                return e;
            }
            case preset_e::TEXT: return text("Text");
            case preset_e::IMAGE:
            {
                element_t e = box({128.0f, 128.0f}, DARK, 0.0f);
                put<&box_style_t::image_fit>(e.own.box, fit_e::CONTAIN);
                return e;
            }
            case preset_e::BAR:
            {
                element_t e = box({240.0f, 16.0f}, DARK, 8.0f);
                put<&box_style_t::fill_color>(e.own.box, BRIGHT);
                put<&content_t::value>(e.content, 0.5f);
                return e;
            }
            case preset_e::BUTTON: return labelled("Button", control_e::BUTTON);
            case preset_e::TOGGLE:
            {
                element_t e = box({48.0f, 24.0f}, DARK, 12.0f);
                put<&box_style_t::border>(e.own.box, 2.0f);
                put<&box_style_t::border_color>(e.own.box, BRIGHT);
                put<&box_style_t::fill_color>(e.own.box, BRIGHT);
                put<&content_t::control>(e.content, control_e::TOGGLE);
                return e;
            }
            case preset_e::SLIDER:
            {
                element_t e = make(preset_e::BAR);
                put<&content_t::control>(e.content, control_e::SLIDER);
                return e;
            }
            case preset_e::CHOICE:
            {
                element_t e = labelled("", control_e::CHOICE);
                e.content.set.remove(field_of<&content_t::text>());
                put<&content_t::items>(e.content, ITEMS);
                element_t list = stack(stack_e::COLUMN);
                put<&layout_style_t::offset>(list.own.layout, {0.0f, 4.0f});
                put<&box_style_t::color>(list.own.box, {0.0f, 0.0f, 0.0f, 0.9f});
                put<&box_style_t::radii>(list.own.box, {8.0f, 8.0f, 8.0f, 8.0f});
                put<&content_t::control>(list.content, control_e::LIST);
                list.children.emplace_back();
                put<&layout_style_t::padding>(list.children[0].own.layout, {8.0f, 4.0f, 8.0f, 4.0f});
                e.children.push_back(std::move(list));
                return e;
            }
            case preset_e::LIST:
            {
                element_t e = box({240.0f, 160.0f}, DARK, 8.0f);
                put<&layout_style_t::gap>(e.own.layout, 4.0f);
                put<&layout_style_t::padding>(e.own.layout, {8.0f, 8.0f, 16.0f, 8.0f});
                put<&layout_style_t::scroll>(e.own.layout, true);
                put<&box_style_t::bar_color>(e.own.box, BRIGHT);
                put<&content_t::items>(e.content, ITEMS);
                e.children.emplace_back();
                return e;
            }
            case preset_e::COUNT: break;
            }
            return {};
        }

        // --- the inspector

        // what is not set shows what the element has, and an edit goes on from there; only set values are saved
        template <typename G>
        void show_unset(G& to, const G& from)
        {
            const reflection::type_t& type = *reflection::type_of<G>();
            for (u32 i = 0; i < type.fields.size(); i++)
            {
                if (to.set.has(i)) { continue; }
                const reflection::field_t& f = type.fields[i];
                f.type->ops.assign(reinterpret_cast<u8*>(&to) + f.offset,
                                   reinterpret_cast<const u8*>(&from) + f.offset);
            }
        }

        void show_unset(content_t& content, style_t& own, u32 node)
        {
            if (node == NONE) { return; }
            const node_t& n = g.shown.nodes[node];
            show_unset(content, n.content);
            show_unset(own.layout, n.style.layout);
            show_unset(own.box, n.style.box);
            show_unset(own.text, n.style.text);
            show_unset(own.effect, n.style.effect);
            show_unset(own.motion, n.style.motion);
            show_unset(own.sound, n.style.sound);
        }

        void draw_document(world_t& world, asset_handle_t handle)
        {
            const reflection::ref_t object = data_edit::value_of(handle);
            if (!object) { return; }
            const history::target_t t = history::asset_target(get_type_id<data_asset_t>(), handle);
            history::watch(world, t);
            constexpr std::string_view SKIP[] = {"root"};
            if (!panels::draw_fields(world, object, SKIP)) { return; }
            data_edit::store(handle);
            history::edited(world, t, "Edit Document");
        }

        void draw_header(const entry_t& e, const std::string& label)
        {
            const std::string text = icons::label(icon_of(g.selected), label);
            ImGui::PushFont(theme::heading_font());
            ImGui::TextUnformatted(text.c_str());
            ImGui::PopFont();
            if (!e.clash) { return; }
            ImGui::PushStyleColor(ImGuiCol_Text, theme::color_vec(theme::color_e::WARNING_TEXT));
            ImGui::TextWrapped("Another element has this name: code reaches only the first one");
            ImGui::PopStyleColor();
        }

        void draw_own(world_t& world, u32 entry)
        {
            ui_document_t* document = value();
            element_t* element = document ? element_at(*document, places_of(entry)) : nullptr;
            if (!element) { return; }
            show_unset(element->content, element->own, g.entries[entry].node);
            std::vector<std::string_view> skip = {"children"};
            if (!element->document && element->overrides.empty()) { skip.emplace_back("overrides"); }
            history::watch(world, target());
            if (!panels::draw_fields(world, reflection::ref_of(*element), skip)) { return; }
            data_edit::store(g.handle);
            history::edited(world, target(), "Edit " + label_of(entry));
        }

        // the document inside this one that has it
        std::string written_in(u32 entry)
        {
            while (step_level(g.entries[entry].step) == 0) { entry = g.entries[entry].parent; }
            const element_t* at = g.entries[g.entries[entry].parent].element;
            for (u32 level = step_level(g.entries[entry].step); level > 1; level--)
            {
                at = &data::get(at->document)->root;
            }
            return assets::path_of(at->document);
        }

        // an element of a document inside this one
        void draw_override(world_t& world, editor_context_t& ctx, u32 entry)
        {
            const entry_t& e = g.entries[entry];
            const std::string file = written_in(entry);
            ImGui::TextDisabled("In %s", std::string(widgets::asset_file_name(file)).c_str());
            ImGui::SameLine();
            const bool opens = ImGui::SmallButton("Open");
            if (e.path.empty())
            {
                ImGui::TextWrapped("%s", e.element->name.empty()
                                             ? "It has no name there: with one it can be changed here"
                                             : "One of a list's items there: changed there");
            }
            else
            {
                ImGui::TextWrapped("What is set here is for this place only");
                ui::override_t values = values_of(entry);
                show_unset(values.content, values.own, e.node);
                history::watch(world, target());
                constexpr std::string_view SKIP[] = {"element"};
                if (panels::draw_fields(world, reflection::ref_of(values), SKIP))
                {
                    set_values(world, entry, values, "Edit " + label_of(entry));
                }
            }
            if (opens) { open(ctx, file); }
        }

        void draw_inspector(world_t& world, editor_context_t& ctx, asset_handle_t handle)
        {
            if (g.handle != handle || !sync())
            {
                if (g.handle != handle && ImGui::Button("Open Document")) { open(ctx, assets::path_of(handle)); }
                draw_document(world, handle);
                return;
            }
            if (g.selected == NONE)
            {
                draw_document(world, handle);
                return;
            }
            const entry_t& e = g.entries[g.selected];
            draw_header(e, label_of(g.selected));
            // each element's groups are folded on their own
            ImGui::PushID(reinterpret_cast<const void*>(e.key));
            if (is_own(g.selected)) { draw_own(world, g.selected); }
            else
            {
                draw_override(world, ctx, g.selected);
            }
            ImGui::PopID();
        }

        template <typename T>
        void document_footer(world_t& world, editor_context_t& ctx, ecs::entity_t entity)
        {
            const asset_handle_t handle = world.registry.get<T>(entity).document;
            if (handle.is_valid() && ImGui::Button("Open Document")) { open(ctx, assets::path_of(handle)); }
        }

        // --- commands

        // an element of the document that is not its root
        bool selected_part()
        { return g.selected < g.entries.size() && is_own(g.selected) && g.entries[g.selected].parent != NONE; }

        void remove_selected(world_t& world, editor_context_t&)
        {
            if (!selected_part()) { return; }
            std::vector<u32> places = places_of(g.selected);
            change(world, "Delete " + label_of(g.selected),
                   [&](ui_document_t& document)
                   {
                       element_t* parent = element_at(document, std::span(places).first(places.size() - 1));
                       if (!parent || places.back() >= parent->children.size()) { return; }
                       parent->children.erase(parent->children.begin() + places.back());
                       // the next one, else the one before, else what held them
                       if (places.back() >= parent->children.size())
                       {
                           if (parent->children.empty()) { places.pop_back(); }
                           else
                           {
                               places.back()--;
                           }
                       }
                   });
            select_steps(std::move(places));
        }

        void set_command(commands::command_e command, const char* id, const char* label, keymap::keys_t keys,
                         bool (*enabled)(const editor_context_t&),
                         void (*run)(world_t&, editor_context_t&, const commands::request_t&))
        {
            commands::set(command, {.id = id,
                                    .label = label,
                                    .keys = keys,
                                    .scope = commands::scope_e::UI_DOCUMENT,
                                    .enabled = enabled,
                                    .run = run});
        }

        void set_commands()
        {
            using commands::command_e;
            using commands::request_t;
            constexpr auto PART = [](const editor_context_t&) { return selected_part(); };
            set_command(command_e::DELETE_ELEMENT, "delete_element", "Delete", {ImGuiKey_Delete}, PART,
                        [](world_t& world, editor_context_t& ctx, const request_t&)
                        {
                            if (sync()) { remove_selected(world, ctx); }
                        });
            set_command(command_e::DUPLICATE_ELEMENT, "duplicate_element", "Duplicate", {ImGuiMod_Ctrl | ImGuiKey_D},
                        PART,
                        [](world_t& world, editor_context_t& ctx, const request_t&)
                        {
                            if (!sync() || !selected_part()) { return; }
                            insert(world, ctx, "Duplicate " + label_of(g.selected), *g.entries[g.selected].element,
                                   place_at(g.selected, true));
                        });
            set_command(
                command_e::COPY_ELEMENT, "copy_element", "Copy", {ImGuiMod_Ctrl | ImGuiKey_C},
                [](const editor_context_t&) { return g.selected < g.entries.size() && is_own(g.selected); },
                [](world_t&, editor_context_t&, const request_t&)
                {
                    if (sync() && g.selected != NONE) { g.copied = *g.entries[g.selected].element; }
                });
            set_command(command_e::CUT_ELEMENT, "cut_element", "Cut", {ImGuiMod_Ctrl | ImGuiKey_X}, PART,
                        [](world_t& world, editor_context_t& ctx, const request_t&)
                        {
                            if (!sync() || !selected_part()) { return; }
                            g.copied = *g.entries[g.selected].element;
                            remove_selected(world, ctx);
                        });
            set_command(
                command_e::PASTE_ELEMENT, "paste_element", "Paste", {ImGuiMod_Ctrl | ImGuiKey_V},
                [](const editor_context_t&) { return g.copied.has_value() && !g.entries.empty(); },
                [](world_t& world, editor_context_t& ctx, const request_t&)
                {
                    if (sync() && g.copied) { insert(world, ctx, "Paste", *g.copied, place_for_new()); }
                });
            set_command(
                command_e::SELECT_PARENT_ELEMENT, "select_parent_element", "Select Parent", {ImGuiKey_Escape},
                [](const editor_context_t&) { return g.selected < g.entries.size(); },
                [](world_t&, editor_context_t& ctx, const request_t&)
                {
                    if (sync() && g.selected != NONE) { select(ctx, g.entries[g.selected].parent); }
                });
        }
    } // namespace

    const char* label_of(preset_e preset)
    {
        constexpr const char* LABELS[] = {"Box", "Column", "Row",    "Overlay", "Text",   "Image",
                                          "Bar", "Button", "Toggle", "Slider",  "Choice", "List"};
        static_assert(std::size(LABELS) == static_cast<size_t>(preset_e::COUNT));
        return LABELS[static_cast<size_t>(preset)];
    }

    void init(editor_context_t&)
    {
        data_edit::add({
            .type_hash = reflection::type_hash<ui_document_t>(),
            .open = [](world_t&, editor_context_t& ctx, const std::string& vfs) { open(ctx, vfs); },
            .draw_inspector = &draw_inspector,
        });
        panels::add_component_footer(reflection::type_hash<ui_screen_t>(), &document_footer<ui_screen_t>);
        panels::add_component_footer(reflection::type_hash<ui_marker_t>(), &document_footer<ui_marker_t>);
        set_commands();
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { close(); });
        // it points into the documents' values
        events::on(events::event_e::TYPES_UNLOADING, [](world_t&, editor_context_t&) { drop_made(); });
    }

    void open(editor_context_t& ctx, const std::string& vfs)
    {
        const asset_handle_t before = g.handle;
        if (assets::find(vfs) != before || !before.is_valid())
        {
            close();
            g.waiting = vfs;
        }
        g.on_document = true;
        g.steps.clear();
        g.selected = NONE;
        ctx.selection.clear();
        ctx.inspected_asset = vfs;
        ImGui::SetWindowFocus("###UI Document");
    }

    void close()
    {
        assets::unpin(g.handle);
        std::optional<element_t> copied = std::move(g.copied);
        const vec2 output = g.output;
        g = {};
        // opened, it is there at once
        g.shown.presence = presence_e::HERE;
        g.copied = std::move(copied);
        g.output = output;
    }

    bool is_open() { return g.handle.is_valid() || !g.waiting.empty(); }
    asset_handle_t document() { return g.handle; }

    void set_output(vec2 size) { g.output = size; }
    vec2 output() { return g.output; }
    void set_states(u8 states) { g.states = states; }
    u8 states() { return g.states; }
    void show_way() { g.going = true; }
    bool has_way() { return std::ranges::any_of(g.shown.nodes, &node_t::comes); }

    bool sync()
    {
        if (!g.waiting.empty() && !asset_watch::pending(asset_files::source_of(g.waiting)))
        {
            g.handle = assets::pin(assets::load(get_type_id<data_asset_t>(), g.waiting));
            g.waiting.clear();
            g.shown.document = data_ref_t<ui_document_t>{g.handle};
        }
        const ui_document_t* document = g.handle.is_valid() ? value() : nullptr;
        if (!document) { return false; }

        force_states();
        // more than once a frame
        const f32 dt = std::exchange(g.moved_in, ImGui::GetFrameCount()) != ImGui::GetFrameCount()
                           ? std::min(ImGui::GetIO().DeltaTime, 0.05f)
                           : 0.0f;
        refresh(g.shown, g.output, 1.0f, dt, !g.going);
        if (g.shown.presence == presence_e::GONE) { g.going = false; }
        if (g.builds != g.shown.builds || g.value != document || g.entries.empty())
        {
            g.builds = g.shown.builds;
            g.value = document;
            make_entries(*document);
        }
        return !g.entries.empty();
    }

    std::span<const entry_t> entries() { return g.entries; }
    shown_t& shown() { return g.shown; }
    std::span<const u32> entry_of_node() { return g.entry_of; }

    u32 selected() { return g.selected; }

    void select(editor_context_t& ctx, u32 entry)
    {
        if (entry != g.selected) { g.states = 0; }
        g.on_document = entry >= g.entries.size();
        g.selected = g.on_document ? NONE : entry;
        g.steps = g.on_document ? std::vector<u32>{} : places_of(entry);
        inspect(ctx);
    }

    bool is_own(u32 entry) { return g.entries[entry].host == NONE; }

    std::string_view icon_of(u32 entry)
    {
        const entry_t& e = g.entries[entry];
        if (e.element->document) { return "ui_document"; }
        if (e.node == NONE) { return "ui.box"; }
        const node_t& node = g.shown.nodes[e.node];
        switch (node.content.control)
        {
        case control_e::BUTTON: return "ui.button";
        case control_e::TOGGLE: return "ui.toggle";
        case control_e::SLIDER: return "ui.slider";
        case control_e::CHOICE: return "ui.choice";
        case control_e::HANDLE: return "ui.handle";
        case control_e::LIST: return "ui.list";
        case control_e::NONE: break;
        }
        if (has<&content_t::items>(node.content)) { return "ui.list"; }
        const style_t& own = e.element->own;
        if (node.content.image || has<&box_style_t::image_fit>(own.box)) { return "ui.image"; }
        if (!node.content.text.empty()) { return "ui.text"; }
        if (has<&content_t::value>(node.content)) { return "ui.bar"; }
        if (e.element->children.empty() && !has<&layout_style_t::stack>(own.layout)) { return "ui.box"; }
        switch (node.style.layout.stack)
        {
        case stack_e::ROW: return "ui.row";
        case stack_e::OVERLAY: return "ui.overlay";
        case stack_e::COLUMN: break;
        }
        return "ui.column";
    }

    std::string label_of(u32 entry)
    {
        const entry_t& e = g.entries[entry];
        if (!e.element->name.empty()) { return e.element->name; }
        if (e.parent == NONE) { return "Root"; }
        if (e.element->document)
        {
            const std::string file(widgets::asset_file_name(assets::path_of(e.element->document)));
            return file.substr(0, file.find('.'));
        }
        if (e.node == NONE) { return "Element"; }
        const node_t& node = g.shown.nodes[e.node];
        if (node.content.control == control_e::NONE && !node.content.text.empty() && node.item == NONE)
        {
            const std::string& text = node.content.text;
            // whole characters, one line
            size_t cut = std::min(text.find('\n'), size_t(40));
            while (cut < text.size() && cut > 0 && (static_cast<u8>(text[cut]) & 0xC0u) == 0x80u) { cut--; }
            return "\"" + text.substr(0, cut) + (cut < text.size() ? "..." : "") + "\"";
        }
        if (node.item != NONE) { return "Item"; }
        const std::string_view icon = icon_of(entry).substr(3);
        std::string kind(icon);
        kind[0] = static_cast<char>(kind[0] - 'a' + 'A');
        return kind;
    }

    place_t place_in(u32 entry) { return {entry, static_cast<u32>(g.entries[entry].element->children.size())}; }

    place_t place_at(u32 entry, bool after)
    {
        const entry_t& e = g.entries[entry];
        if (e.parent == NONE) { return place_in(entry); }
        return {e.parent, step_place(e.step) + (after ? 1u : 0u)};
    }

    place_t place_for_new()
    {
        u32 entry = g.selected != NONE ? g.selected : 0;
        if (!is_own(entry)) { entry = g.entries[entry].host; }
        return is_leaf(entry) ? place_at(entry, true) : place_in(entry);
    }

    void add(world_t& world, editor_context_t& ctx, preset_e preset, const place_t& at)
    {
        element_t element = make(preset);
        if (stack_of(at.parent) == stack_e::OVERLAY) { put<&layout_style_t::anchor>(element.own.layout, {0.5f, 0.5f}); }
        insert(world, ctx, std::string("Add ") + label_of(preset), std::move(element), at);
    }

    namespace
    {
        enum class drop_e : u8
        {
            NONE,
            IMAGE,
            FONT,
            DOCUMENT,
            STYLE,
        };

        drop_e drop_of(const std::string& vfs)
        {
            if (assets::path_is(vfs, get_type_id<texture_t>())) { return drop_e::IMAGE; }
            if (assets::path_is(vfs, get_type_id<font_t>())) { return drop_e::FONT; }
            if (!assets::path_is(vfs, get_type_id<data_asset_t>())) { return drop_e::NONE; }
            const u32 type = data::peek_type(vfs);
            if (type == reflection::type_hash<ui_style_t>()) { return drop_e::STYLE; }
            if (type != reflection::type_hash<ui_document_t>()) { return drop_e::NONE; }
            return assets::find(vfs) != g.handle ? drop_e::DOCUMENT : drop_e::NONE;
        }
    } // namespace

    bool can_drop(const std::string& vfs) { return drop_of(vfs) != drop_e::NONE; }

    void drop(world_t& world, editor_context_t& ctx, const std::string& vfs, u32 entry, const vec2* at)
    {
        const drop_e kind = drop_of(vfs);
        if (kind == drop_e::STYLE || kind == drop_e::FONT)
        {
            if (!is_own(entry) && g.entries[entry].path.empty()) { return; }
            ui::override_t values = values_of(entry);
            if (kind == drop_e::STYLE) { values.style = data_ref_t<ui_style_t>{assets::load<data_asset_t>(vfs)}; }
            else
            {
                put<&text_style_t::font>(values.own.text, assets::load<font_t>(vfs));
            }
            const history::target_t t = target();
            history::begin(world, kind == drop_e::STYLE ? "Set Style" : "Set Font", {&t, 1});
            set_values(world, entry, values, {});
            history::end(world);
            select(ctx, entry);
            return;
        }

        element_t element;
        if (kind == drop_e::IMAGE) { put<&content_t::image>(element.content, assets::load<texture_t>(vfs)); }
        else if (kind == drop_e::DOCUMENT)
        {
            element.document = data_ref_t<ui_document_t>{assets::load<data_asset_t>(vfs)};
        }
        else
        {
            return;
        }
        if (!is_own(entry)) { entry = g.entries[entry].host; }
        const place_t place = is_leaf(entry) ? place_at(entry, true) : place_in(entry);
        if (at && stack_of(place.parent) == stack_e::OVERLAY) { put<&layout_style_t::offset>(element.own.layout, *at); }
        insert(world, ctx, kind == drop_e::IMAGE ? "Add Image" : "Add Document", std::move(element), place);
    }

    void rename(world_t& world, u32 entry, const std::string& name)
    {
        if (!is_own(entry) || g.entries[entry].element->name == name) { return; }
        const std::vector<u32> places = places_of(entry);
        change(world, "Rename " + label_of(entry),
               [&](ui_document_t& document)
               {
                   if (element_t* element = element_at(document, places)) { element->name = name; }
               });
    }

    bool can_move(u32 entry, const place_t& to)
    {
        if (!is_own(entry) || !is_own(to.parent) || g.entries[entry].parent == NONE) { return false; }
        // not into itself
        return to.parent < entry || to.parent >= g.entries[entry].end;
    }

    void move(world_t& world, editor_context_t& ctx, u32 entry, const place_t& to)
    {
        if (!can_move(entry, to)) { return; }
        const std::vector<u32> from = places_of(entry);
        std::vector<u32> into = places_of(to.parent);
        const size_t level = from.size() - 1;
        const std::span<const u32> held = std::span(from).first(level);
        u32 index = to.index;
        const bool same = std::ranges::equal(into, held);
        if (same && (index == from.back() || index == from.back() + 1)) { return; }

        change(world, (same ? "Reorder " : "Move ") + label_of(entry),
               [&](ui_document_t& document)
               {
                   element_t* parent = element_at(document, held);
                   if (!parent || from.back() >= parent->children.size()) { return; }
                   element_t element = std::move(parent->children[from.back()]);
                   parent->children.erase(parent->children.begin() + from.back());
                   // the places after it moved up
                   if (same && index > from.back()) { index--; }
                   if (into.size() > level && std::ranges::equal(std::span(into).first(level), held) &&
                       into[level] > from.back())
                   {
                       into[level]--;
                   }
                   parent = element_at(document, into);
                   index = std::min(index, static_cast<u32>(parent->children.size()));
                   parent->children.insert(parent->children.begin() + index, std::move(element));
               });
        into.push_back(index);
        select_steps(std::move(into));
        inspect(ctx);
    }

    void wrap(world_t& world, u32 entry, preset_e container)
    {
        if (!is_own(entry) || g.entries[entry].parent == NONE || g.entries[entry].node == NONE) { return; }
        const std::vector<u32> places = places_of(entry);
        const layout_style_t now = g.shown.nodes[g.entries[entry].node].style.layout;
        const auto shares = [](const length_t& l) { return l.unit == unit_e::PERCENT || l.unit == unit_e::GROW; };
        change(world, std::string("Wrap in ") + label_of(container),
               [&](ui_document_t& document)
               {
                   element_t* element = element_at(document, places);
                   if (!element) { return; }
                   element_t around = stack(container == preset_e::ROW       ? stack_e::ROW
                                            : container == preset_e::OVERLAY ? stack_e::OVERLAY
                                                                             : stack_e::COLUMN);
                   // it stays where it was
                   layout_style_t& own = element->own.layout;
                   layout_style_t& outer = around.own.layout;
                   put<&layout_style_t::padding>(outer, {});
                   if (now.anchor.x != 0.0f || now.anchor.y != 0.0f)
                   {
                       put<&layout_style_t::anchor>(outer, now.anchor);
                       put<&layout_style_t::anchor>(own, {});
                   }
                   if (now.offset.x != 0.0f || now.offset.y != 0.0f)
                   {
                       put<&layout_style_t::offset>(outer, now.offset);
                       put<&layout_style_t::offset>(own, {});
                   }
                   // a share of what held it: the new one has it, and it all of that
                   if (shares(now.width))
                   {
                       put<&layout_style_t::width>(outer, now.width);
                       put<&layout_style_t::width>(own, percent(100.0f));
                   }
                   if (shares(now.height))
                   {
                       put<&layout_style_t::height>(outer, now.height);
                       put<&layout_style_t::height>(own, percent(100.0f));
                   }
                   around.children.push_back(std::move(*element));
                   *element = std::move(around);
               });
        select_steps(places);
    }

    ui::override_t values_of(u32 entry)
    {
        const entry_t& e = g.entries[entry];
        if (is_own(entry)) { return {.content = e.element->content, .style = e.element->style, .own = e.element->own}; }
        for (const ui::override_t& o : g.entries[e.host].element->overrides)
        {
            if (o.element == e.path) { return o; }
        }
        return {.element = e.path};
    }

    void begin_edit(world_t& world) { history::watch(world, target()); }

    void set_values(world_t& world, u32 entry, const ui::override_t& values, std::string_view label)
    {
        ui_document_t* document = value();
        const entry_t& e = g.entries[entry];
        const bool own = is_own(entry);
        element_t* element = document ? element_at(*document, places_of(own ? entry : e.host)) : nullptr;
        if (!element) { return; }
        if (own)
        {
            element->content = values.content;
            element->style = values.style;
            element->own = values.own;
        }
        else
        {
            const style_t& s = values.own;
            const bool any = values.content.set.any() || values.style || s.layout.set.any() || s.box.set.any() ||
                             s.text.set.any() || s.effect.set.any();
            const auto o = std::ranges::find(element->overrides, e.path, &ui::override_t::element);
            if (!any)
            {
                if (o != element->overrides.end()) { element->overrides.erase(o); }
            }
            else if (o != element->overrides.end()) { *o = values; }
            else
            {
                element->overrides.push_back(values);
            }
        }
        data_edit::store(g.handle);
        if (!label.empty()) { history::edited(world, target(), label); }
    }
} // namespace tau::editor::ui_edit
