#include "effect_edit.h"

#include "imgui.h"
#include "tau-editor/asset_files.h"
#include "tau-editor/asset_watch.h"
#include "tau-editor/data_edit.h"
#include "tau-editor/events.h"
#include "tau-editor/history.h"
#include "tau-editor/node_edit.h"
#include "tau-editor/particle_edit.h"
#include "tau-editor/widgets.h"
#include "tau/assets/data.h"
#include "tau/hash.h"
#include "tau/nodes/program.h"
#include "tau/particles/compile.h"
#include "tau/reflection.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tau::editor::effect_edit
{
    namespace
    {
        namespace detail = particles::detail;
        using nodes::type_e;
        using canvas_link_t = node_canvas::link_t;
        using canvas_pin_t = node_canvas::pin_t;

        // of the graph
        constexpr f32 COLUMN_GAP = 72.0f;
        constexpr f32 ROW_GAP = 32.0f;
        constexpr vec2 PASTED_BY = {32.0f, 32.0f};
        constexpr u32 STARTED_BURST = 8;

        struct state_t
        {
            asset_handle_t handle;
            // new, its first cook still queued: loaded once it lands
            std::string waiting;

            particle_effect_t* value = nullptr;
            // what the rest was made from
            u32 version = 0;
            u32 library = 0;
            // of the effects it plays
            u64 played = 0;
            std::unordered_map<u32, found_t> found;
            // how wide a node's ANY pins are
            std::unordered_map<u32, u32> widths;
            // never placed: where they are shown
            bool stacked = false;
            std::unordered_map<u32, vec2> places;
        };
        state_t g;

        struct copied_step_t
        {
            u32 list = 0;
            nodes::node_t node;
        };
        struct copied_t
        {
            // links to and among them
            particle_effect_t of;
            std::vector<copied_step_t> steps;
            // links from what was not copied hold in there only
            asset_handle_t from;
            vec2 corner;

            bool empty() const
            {
                return of.inputs.empty() && of.emitters.empty() && of.effects.empty() && of.nodes.empty() &&
                       steps.empty();
            }
        };
        copied_t g_copied;

        history::target_t target() { return history::asset_target(get_type_id<data_asset_t>(), g.handle); }

        const nodes::def_t* def_of(const nodes::node_t& node) { return nodes::library().find(node.type); }

        // everything with an id
        template <typename E, typename F>
        void each(E& effect, F&& fn)
        {
            for (u32 i = 0; i < effect.emitters.size(); i++)
            {
                fn(found_t{kind_e::EMITTER, i}, effect.emitters[i].id);
                const auto lists = detail::lists();
                for (u32 l = 0; l < lists.size(); l++)
                {
                    auto& steps = effect.emitters[i].*lists[l].steps;
                    for (u32 s = 0; s < steps.size(); s++) { fn(found_t{kind_e::STEP, i, l, s}, steps[s].id); }
                }
            }
            for (u32 i = 0; i < effect.nodes.size(); i++) { fn(found_t{kind_e::NODE, i}, effect.nodes[i].id); }
            for (u32 i = 0; i < effect.effects.size(); i++) { fn(found_t{kind_e::CHILD, i}, effect.effects[i].id); }
            for (u32 i = 0; i < effect.inputs.size(); i++) { fn(found_t{kind_e::INPUT, i}, effect.inputs[i].id); }
            for (u32 i = 0; i < effect.groups.size(); i++) { fn(found_t{kind_e::GROUP, i}, effect.groups[i].id); }
        }

        bool has_place(kind_e kind) { return kind != kind_e::NONE && kind != kind_e::STEP && kind != kind_e::GROUP; }

        // the group a node is in, null: none
        nodes::group_t* group_of(particle_effect_t& effect, u32 id)
        {
            const auto it = std::ranges::find_if(effect.groups, [id](const nodes::group_t& one)
                                                 { return std::ranges::find(one.nodes, id) != one.nodes.end(); });
            return it != effect.groups.end() ? &*it : nullptr;
        }

        void leave_group(particle_effect_t& effect, u32 id)
        {
            for (nodes::group_t& one : effect.groups) { std::erase(one.nodes, id); }
        }

        void drop_empty_groups(particle_effect_t& effect)
        {
            std::erase_if(effect.groups, [](const nodes::group_t& one) { return one.nodes.empty(); });
        }

        vec2* at_of(particle_effect_t& e, const found_t& f)
        {
            switch (f.kind)
            {
            case kind_e::EMITTER: return &e.emitters[f.index].at;
            case kind_e::NODE: return &e.nodes[f.index].at;
            case kind_e::CHILD: return &e.effects[f.index].at;
            case kind_e::INPUT: return &e.inputs[f.index].at;
            case kind_e::STEP:
            case kind_e::GROUP:
            case kind_e::NONE: break;
            }
            return nullptr;
        }

        u32 last_id(const particle_effect_t& effect)
        {
            u32 last = 0;
            each(effect, [&last](const found_t&, u32 id) { last = std::max(last, id); });
            return last;
        }

        // half of them or more on top of another one
        bool are_stacked(particle_effect_t& effect)
        {
            std::map<std::pair<f32, f32>, u32> at;
            u32 count = 0;
            each(effect,
                 [&](const found_t& f, u32)
                 {
                     const vec2* p = at_of(effect, f);
                     if (!p) { return; }
                     at[{p->x, p->y}]++;
                     count++;
                 });
            u32 on_top = 0;
            for (const auto& [place, there] : at) { on_top += there > 1 ? there : 0; }
            return on_top * 2 > count;
        }

        void keep_places()
        {
            if (!g.stacked) { return; }
            each(*g.value,
                 [](const found_t& f, u32 id)
                 {
                     vec2* at = at_of(*g.value, f);
                     const auto shown = g.places.find(id);
                     if (at && shown != g.places.end()) { *at = shown->second; }
                 });
        }

        u64 played_versions()
        {
            u64 all = 0;
            for (const particle_child_t& c : g.value->effects)
            {
                const data_asset_t* played = assets::get(asset_t<data_asset_t>{c.effect.handle});
                all = all * 31 + (played ? played->version : 0);
            }
            return all;
        }

        // what goes to a played effect's exposed values by the names they have now
        void use_names()
        {
            for (particle_child_t& c : g.value->effects)
            {
                const particle_effect_t* played = data::get(c.effect);
                if (!played) { continue; }
                const auto name_now = [played](const std::string& name)
                {
                    const nodes::input_t* now = nodes::input_of(played->inputs, name);
                    return now ? now->name : name;
                };
                for (nodes::value_t& v : c.values)
                {
                    const std::string now = name_now(v.input);
                    if (!nodes::find(c.values, now)) { v.input = now; }
                }
                for (nodes::link_t& l : g.value->links)
                {
                    if (l.to != c.id) { continue; }
                    const std::string now = name_now(l.input);
                    if (!link_to(c.id, now)) { l.input = now; }
                }
            }
        }

        void refresh()
        {
            const data_asset_t* asset = assets::get(asset_t<data_asset_t>{g.handle});
            g.version = asset ? asset->version : 0;
            g.library = nodes::library().version;
            g.played = played_versions();
            g.found.clear();
            g.widths.clear();
            each(*g.value, [](const found_t& f, u32 id) { g.found.emplace(id, f); });
            use_names();
            g.stacked = are_stacked(*g.value);
        }

        template <typename F>
        void change(world_t& world, std::string_view label, F&& fn)
        {
            const history::target_t t = target();
            history::begin(world, label, {&t, 1});
            keep_places();
            fn(*g.value);
            data_edit::store(g.handle);
            history::end(world);
            refresh();
        }

        // --- pins

        struct end_t
        {
            std::string name;
            type_e type = type_e::ANY;
            // a node's or step's
            const nodes::pin_t* def = nullptr;
            // an effect's
            const nodes::input_t* exposed = nullptr;
        };

        std::optional<end_t> end_of(const canvas_pin_t& pin)
        {
            const found_t f = find(pin.node);
            switch (f.kind)
            {
            case kind_e::EMITTER:
                if (!pin.output && pin.name == hash_string(detail::STARTED_BY))
                {
                    return end_t{std::string(detail::STARTED_BY), type_e::EVENT};
                }
                for (const reflection::field_t& field : reflection::type_of<particle_emitter_t>()->fields)
                {
                    if (hash_string(field.name) != pin.name || pin.output || !detail::takes_link(field.name))
                    {
                        continue;
                    }
                    return end_t{field.key(), type_e::FLOAT};
                }
                break;
            case kind_e::STEP:
                if (pin.output)
                {
                    const bool starts = detail::lists()[f.list].steps == &particle_emitter_t::start_others;
                    if (!starts || pin.name != hash_string(detail::STARTS)) { break; }
                    return end_t{std::string(detail::STARTS), type_e::EVENT};
                }
                [[fallthrough]];
            case kind_e::NODE:
            {
                const nodes::def_t* def = def_of(*node_of(pin.node));
                if (!def) { break; }
                for (const nodes::pin_t& p : pin.output ? def->outputs : def->inputs)
                {
                    if (hash_string(p.member.name) == pin.name) { return end_t{p.member.name, p.type, &p}; }
                }
                break;
            }
            case kind_e::CHILD:
                if (const particle_effect_t* effect = data::get(g.value->effects[f.index].effect);
                    effect && !pin.output)
                {
                    for (const nodes::input_t& i : effect->inputs)
                    {
                        if (hash_string(i.name) != pin.name) { continue; }
                        return end_t{i.name, nodes::type_of(i.type), nullptr, &i};
                    }
                }
                break;
            case kind_e::INPUT:
                if (pin.output && pin.name == hash_string(nodes::RESULT))
                {
                    return end_t{std::string(nodes::RESULT), nodes::type_of(g.value->inputs[f.index].type)};
                }
                break;
            case kind_e::GROUP:
            case kind_e::NONE: break;
            }
            return std::nullopt;
        }

        bool type_fits(type_e from, type_e to)
        { return to == type_e::ANY ? nodes::width(from) != 0 : nodes::fits(from, to); }

        // as its first number of inputs fits it: the same type before another one
        const nodes::pin_t* fitting(const std::vector<nodes::pin_t>& pins, type_e type, bool outputs)
        {
            const nodes::pin_t* found = nullptr;
            for (const nodes::pin_t& p : pins)
            {
                if (p.type == type) { return &p; }
                const bool fit =
                    outputs ? type_fits(p.type == type_e::ANY ? type_e::FLOAT : p.type, type) : type_fits(type, p.type);
                if (fit && !found) { found = &p; }
            }
            return found;
        }

        std::optional<nodes::link_t> named(const canvas_link_t& link)
        {
            const std::optional<end_t> from = end_of(link.from);
            const std::optional<end_t> to = end_of(link.to);
            if (!from || !to) { return std::nullopt; }
            return nodes::link_t{link.from.node, from->name, link.to.node, to->name};
        }

        void put_link(particle_effect_t& effect, nodes::link_t link)
        {
            std::erase_if(effect.links,
                          [&link](const nodes::link_t& l) { return l.to == link.to && l.input == link.input; });
            effect.links.push_back(std::move(link));
        }

        // an emitter just linked to what starts it would start none
        void start_some(particle_effect_t& effect, const nodes::link_t& link)
        {
            const auto e = std::ranges::find(effect.emitters, link.to, &particle_emitter_t::id);
            if (link.input != detail::STARTED_BY || e == effect.emitters.end()) { return; }
            const auto unset = [&](std::string_view field)
            {
                const auto sets = [&](const nodes::link_t& l) { return l.to == link.to && l.input == field; };
                return detail::applies(effect, *e, field, nodes::library()) && std::ranges::none_of(effect.links, sets);
            };
            if (e->burst == 0 && unset("burst")) { e->burst = STARTED_BURST; }
            if (e->rate <= 0.0f && unset("rate")) { e->rate = particle_emitter_t().rate; }
        }

        bool is_link_to(const nodes::link_t& l, const canvas_pin_t& to)
        { return l.to == to.node && hash_string(l.input) == to.name; }

        // whether id is among what `of` is made from
        bool made_from(const particle_effect_t& effect, u32 of, u32 id, std::unordered_set<u32>& seen)
        {
            if (of == id) { return true; }
            if (!seen.insert(of).second) { return false; }
            return std::ranges::any_of(effect.links, [&](const nodes::link_t& l)
                                       { return l.to == of && made_from(effect, l.from, id, seen); });
        }

        // "size" is there, or was: "size 2"
        std::string free_name(const particle_effect_t& effect, const std::string& wanted)
        {
            const auto taken = [&effect](const std::string& name)
            { return nodes::input_of(effect.inputs, name) != nullptr; };
            std::string name = wanted;
            for (u32 n = 2; taken(name); n++) { name = wanted + " " + std::to_string(n); }
            return name;
        }

        // --- arranged

        // blocks in columns by what they lead to: single nodes, or whole groups arranged before
        struct layout_t
        {
            const particle_effect_t& effect;
            // of each step and node its block, how far down that it is
            std::unordered_map<u32, u32> holder = {};
            std::unordered_map<u32, f32> depth = {};
            std::unordered_map<u32, vec2> size = {};
            // the blocks' places
            std::unordered_map<u32, vec2> out = {};

            std::optional<u32> block_of(u32 id) const
            {
                const auto it = holder.find(id);
                return it != holder.end() ? std::optional(it->second) : std::nullopt;
            }

            // roots under each other, what they are made from in columns to their left; returns the right edge
            f32 place(std::span<const u32> roots, f32 left)
            {
                std::unordered_map<u32, u32> layer;
                std::vector<u32> order;
                std::vector<u32> path;
                const std::function<void(u32, u32)> walk = [&](u32 block, u32 at)
                {
                    path.push_back(block);
                    for (const nodes::link_t& l : effect.links)
                    {
                        const std::optional<u32> from = block_of(l.from);
                        if (!from || block_of(l.to) != block || out.contains(*from)) { continue; }
                        // blocks may feed each other
                        if (std::ranges::find(path, *from) != path.end()) { continue; }
                        if (std::ranges::find(roots, *from) != roots.end()) { continue; }
                        const auto [known, first] = layer.emplace(*from, 0);
                        if (first) { order.push_back(*from); }
                        if (known->second >= at) { continue; }
                        known->second = at;
                        walk(*from, at + 1);
                    }
                    path.pop_back();
                };
                for (const u32 r : roots) { walk(r, 1); }

                std::vector<std::vector<u32>> columns(1, {roots.begin(), roots.end()});
                for (const u32 block : order)
                {
                    const u32 at = layer[block];
                    columns.resize(std::max<size_t>(columns.size(), at + 1));
                    columns[at].push_back(block);
                }

                std::vector<f32> widths(columns.size(), 0.0f);
                f32 right = left;
                for (size_t c = 0; c < columns.size(); c++)
                {
                    for (const u32 block : columns[c]) { widths[c] = std::max(widths[c], size[block].x); }
                    right += widths[c] + (c > 0 ? COLUMN_GAP : 0.0f);
                }
                f32 x = right;
                for (size_t c = 0; c < columns.size(); c++)
                {
                    x -= widths[c];
                    // beside the first pin each goes to
                    std::unordered_map<u32, f32> wanted;
                    for (const u32 block : columns[c])
                    {
                        f32 y = 1e9f;
                        for (const nodes::link_t& l : effect.links)
                        {
                            const std::optional<u32> to = block_of(l.to);
                            if (!to || block_of(l.from) != block || !out.contains(*to)) { continue; }
                            y = std::min(y, out[*to].y + depth[l.to] - depth[l.from]);
                        }
                        wanted[block] = y < 1e9f ? y : 0.0f;
                    }
                    if (c > 0)
                    {
                        std::ranges::stable_sort(columns[c], {}, [&wanted](u32 block) { return wanted[block]; });
                    }
                    f32 y = c > 0 ? -1e9f : 0.0f;
                    for (const u32 block : columns[c])
                    {
                        y = std::max(y, c > 0 ? wanted[block] : y);
                        out[block] = {std::round(x + widths[c] - size[block].x), std::round(y)};
                        y += size[block].y + ROW_GAP;
                    }
                    x -= COLUMN_GAP;
                }
                return right;
            }

            // blocks that give something to another one
            std::unordered_set<u32> used() const
            {
                std::unordered_set<u32> found;
                for (const nodes::link_t& l : effect.links)
                {
                    const std::optional<u32> from = block_of(l.from);
                    const std::optional<u32> to = block_of(l.to);
                    if (from && to && from != to) { found.insert(*from); }
                }
                return found;
            }
        };

        std::unordered_map<u32, vec2> arranged(const canvas_t& canvas)
        {
            // every step's node, and where in it it is
            struct held_t
            {
                u32 node = 0;
                f32 depth = 0.0f;
            };
            std::unordered_map<u32, held_t> held;
            // by the graph's order
            std::vector<u32> all;
            u32 emitter = 0;
            each(*g.value,
                 [&](const found_t& f, u32 id)
                 {
                     if (f.kind == kind_e::EMITTER) { emitter = id; }
                     if (has_place(f.kind)) { all.push_back(id); }
                     if (f.kind == kind_e::GROUP) { return; }
                     held_t h = {f.kind == kind_e::STEP ? emitter : id};
                     const auto part = canvas.rects.find(id);
                     const auto node = canvas.rects.find(h.node);
                     if (part != canvas.rects.end() && node != canvas.rects.end())
                     {
                         h.depth = part->second.min.y - node->second.min.y;
                     }
                     held.emplace(id, h);
                 });
            const auto size_of = [&canvas](u32 id) { return canvas.size_of(id).value_or(vec2{240.0f, 80.0f}); };

            layout_t outer = {.effect = *g.value};
            for (const auto& [id, h] : held)
            {
                outer.holder[id] = h.node;
                outer.depth[id] = h.depth;
            }
            for (const u32 id : all) { outer.size[id] = size_of(id); }

            // each group by itself, then as one block
            std::unordered_map<u32, vec2> in_group;
            for (const nodes::group_t& group : g.value->groups)
            {
                layout_t inner = {.effect = *g.value};
                for (const auto& [id, h] : held)
                {
                    if (std::ranges::find(group.nodes, h.node) == group.nodes.end()) { continue; }
                    inner.holder[id] = h.node;
                    inner.depth[id] = h.depth;
                    inner.size[h.node] = size_of(h.node);
                }
                const std::unordered_set<u32> used = inner.used();
                std::vector<u32> roots;
                for (const u32 id : all)
                {
                    if (inner.holder.contains(id) && !used.contains(id)) { roots.push_back(id); }
                }
                inner.place(roots, 0.0f);
                vec2 min = {1e9f, 1e9f};
                vec2 max = {-1e9f, -1e9f};
                for (const auto& [id, at] : inner.out)
                {
                    const vec2 size = size_of(id);
                    min = {std::min(min.x, at.x), std::min(min.y, at.y)};
                    max = {std::max(max.x, at.x + size.x), std::max(max.y, at.y + size.y)};
                }
                if (min.x > max.x) { continue; }
                const node_canvas::inset_t inset = node_canvas::group_inset(canvas, group.id, group.nodes);
                outer.size[group.id] = {max.x - min.x + 2.0f * inset.side, max.y - min.y + inset.top + inset.bottom};
                for (const auto& [id, at] : inner.out)
                {
                    in_group[id] = {at.x - min.x + inset.side, at.y - min.y + inset.top};
                }
                for (const auto& [id, node] : inner.holder)
                {
                    outer.holder[id] = group.id;
                    outer.depth[id] += in_group[node].y;
                }
            }

            // what leads nowhere is left of all, then a column each for the emitters, the effects under each other
            const std::unordered_set<u32> used = outer.used();
            std::vector<u32> emitters;
            std::vector<u32> children;
            const auto add = [&outer](std::vector<u32>& to, u32 id)
            {
                const u32 block = outer.holder[id];
                if (std::ranges::find(to, block) == to.end()) { to.push_back(block); }
            };
            for (const particle_emitter_t& e : g.value->emitters) { add(emitters, e.id); }
            for (const particle_child_t& c : g.value->effects) { add(children, c.id); }
            std::erase_if(children, [&](u32 c) { return std::ranges::find(emitters, c) != emitters.end(); });
            std::vector<u32> loose;
            for (const u32 id : all)
            {
                const u32 block = outer.holder[id];
                const auto is_in = [block](const std::vector<u32>& list)
                { return std::ranges::find(list, block) != list.end(); };
                if (!used.contains(block) && !is_in(emitters) && !is_in(children)) { add(loose, id); }
            }
            f32 x = 0.0f;
            if (!loose.empty()) { x = outer.place(loose, x) + COLUMN_GAP; }
            for (const u32 e : emitters)
            {
                if (!outer.out.contains(e)) { x = outer.place({&e, 1}, x) + COLUMN_GAP; }
            }
            std::erase_if(children, [&outer](u32 c) { return outer.out.contains(c); });
            if (!children.empty()) { outer.place(children, x); }

            std::unordered_map<u32, vec2> out;
            for (const u32 id : all)
            {
                const auto block = outer.out.find(outer.holder[id]);
                if (block == outer.out.end()) { continue; }
                const auto inside = in_group.find(id);
                const vec2 in = inside != in_group.end() ? inside->second : vec2{};
                out[id] = {std::round(block->second.x + in.x), std::round(block->second.y + in.y)};
            }
            return out;
        }

        // --- copies

        copied_t copy_of(std::span<const u32> ids)
        {
            copied_t out;
            out.from = g.handle;
            const std::unordered_set<u32> wanted(ids.begin(), ids.end());
            std::unordered_set<u32> all = wanted;
            // in the effect's order, steps keep theirs
            std::vector<u32> ordered;
            each(*g.value,
                 [&](const found_t&, u32 id)
                 {
                     if (wanted.contains(id)) { ordered.push_back(id); }
                 });
            out.corner = {1e9f, 1e9f};
            for (const u32 id : ordered)
            {
                const found_t f = find(id);
                switch (f.kind)
                {
                case kind_e::EMITTER:
                {
                    const particle_emitter_t& e = out.of.emitters.emplace_back(g.value->emitters[f.index]);
                    for (const detail::list_t& l : detail::lists())
                    {
                        for (const nodes::node_t& n : e.*l.steps) { all.insert(n.id); }
                    }
                    break;
                }
                case kind_e::STEP:
                    // with its emitter already
                    if (!wanted.contains(g.value->emitters[f.index].id))
                    {
                        out.steps.push_back({f.list, *node_of(id)});
                    }
                    break;
                case kind_e::NODE: out.of.nodes.push_back(g.value->nodes[f.index]); break;
                case kind_e::CHILD: out.of.effects.push_back(g.value->effects[f.index]); break;
                case kind_e::INPUT: out.of.inputs.push_back(g.value->inputs[f.index]); break;
                case kind_e::GROUP:
                case kind_e::NONE: break;
                }
                if (!has_place(f.kind)) { continue; }
                const vec2 at = place_of(id);
                out.corner = {std::min(out.corner.x, at.x), std::min(out.corner.y, at.y)};
            }
            // where they were shown
            each(out.of,
                 [&out](const found_t& f, u32 id)
                 {
                     if (vec2* at = at_of(out.of, f)) { *at = place_of(id); }
                 });
            if (out.corner.x == 1e9f) { out.corner = {}; }
            // with all that is in them
            for (const nodes::group_t& group : g.value->groups)
            {
                const auto in = [&wanted](u32 id) { return wanted.contains(id); };
                if (!group.nodes.empty() && std::ranges::all_of(group.nodes, in)) { out.of.groups.push_back(group); }
            }
            for (const nodes::link_t& l : g.value->links)
            {
                if (all.contains(l.to)) { out.of.links.push_back(l); }
            }
            return out;
        }

        std::vector<u32> put(world_t& world, std::string_view label, copied_t from, vec2 by,
                             std::span<const u32> selected)
        {
            // where steps go: after the last selected one, else to a selected emitter
            std::optional<found_t> after;
            for (const u32 id : selected)
            {
                const found_t f = find(id);
                if (f.kind == kind_e::STEP || f.kind == kind_e::EMITTER) { after = f; }
            }
            if (!after && g.value->emitters.size() == 1) { after = {kind_e::EMITTER, 0}; }
            if (!after) { from.steps.clear(); }
            if (from.empty()) { return {}; }

            std::vector<u32> made;
            change(world, label,
                   [&](particle_effect_t& effect)
                   {
                       u32 last = last_id(effect);
                       std::unordered_map<u32, u32> ids;
                       const auto renew = [&](u32& id)
                       {
                           ids.emplace(id, ++last);
                           id = last;
                       };
                       const auto place = [&](auto& one)
                       {
                           renew(one.id);
                           one.at = {one.at.x + by.x, one.at.y + by.y};
                           made.push_back(one.id);
                       };
                       for (particle_emitter_t& e : from.of.emitters)
                       {
                           place(e);
                           for (const detail::list_t& l : detail::lists())
                           {
                               for (nodes::node_t& n : e.*l.steps) { renew(n.id); }
                           }
                           effect.emitters.push_back(std::move(e));
                       }
                       for (nodes::node_t& n : from.of.nodes)
                       {
                           place(n);
                           effect.nodes.push_back(std::move(n));
                       }
                       for (particle_child_t& c : from.of.effects)
                       {
                           place(c);
                           effect.effects.push_back(std::move(c));
                       }
                       for (nodes::input_t& i : from.of.inputs)
                       {
                           place(i);
                           i.name = free_name(effect, i.name);
                           i.former.clear();
                           effect.inputs.push_back(std::move(i));
                       }
                       for (nodes::group_t& group : from.of.groups)
                       {
                           for (u32& id : group.nodes) { id = ids.at(id); }
                           renew(group.id);
                           made.push_back(group.id);
                           effect.groups.push_back(std::move(group));
                       }
                       u32 step = after && after->kind == kind_e::STEP ? after->step + 1 : 0;
                       for (copied_step_t& s : from.steps)
                       {
                           renew(s.node.id);
                           made.push_back(s.node.id);
                           auto& steps = effect.emitters[after->index].*detail::lists()[s.list].steps;
                           const bool there = after->kind == kind_e::STEP && after->list == s.list;
                           const size_t at = there ? step++ : steps.size();
                           steps.insert(steps.begin() + static_cast<std::ptrdiff_t>(at), std::move(s.node));
                       }

                       const bool same = from.from == g.handle;
                       for (nodes::link_t l : from.of.links)
                       {
                           const auto source = ids.find(l.from);
                           if (source == ids.end() && (!same || find(l.from).kind == kind_e::NONE)) { continue; }
                           if (source != ids.end()) { l.from = source->second; }
                           const auto to = ids.find(l.to);
                           // of a step that found no place
                           if (to == ids.end()) { continue; }
                           l.to = to->second;
                           effect.links.push_back(std::move(l));
                       }
                   });
            return made;
        }

        // "Move Gravity", "Move 3 Nodes"
        std::string of_these(std::string_view verb, std::span<const u32> ids)
        {
            // a group's own comes after its nodes
            const bool group = !ids.empty() && find(ids.back()).kind == kind_e::GROUP;
            const bool one =
                ids.size() == 1 || (group && ids.size() == g.value->groups[find(ids.back()).index].nodes.size() + 1);
            const std::string what = one ? label_of(ids.back()) : std::to_string(ids.size()) + " Nodes";
            return std::string(verb) + " " + what;
        }
    } // namespace

    void init()
    {
        events::on(events::event_e::PROJECT_OPENED, [](world_t&, editor_context_t&) { close(); });
        // it points into the effect's value
        events::on(events::event_e::TYPES_UNLOADING, [](world_t&, editor_context_t&) { g.value = nullptr; });
    }

    void open(editor_context_t&, const std::string& vfs)
    {
        const asset_handle_t before = g.handle;
        if (assets::find(vfs) != before || !before.is_valid())
        {
            close();
            g.waiting = vfs;
        }
        ImGui::SetWindowFocus("###Particle Graph");
    }

    void close()
    {
        assets::unpin(g.handle);
        g = {};
    }

    bool is_open() { return g.handle.is_valid() || !g.waiting.empty(); }
    asset_handle_t effect() { return g.handle; }

    bool sync()
    {
        if (!g.waiting.empty() && !asset_watch::pending(asset_files::source_of(g.waiting)))
        {
            g.handle = assets::pin(assets::load(get_type_id<data_asset_t>(), g.waiting));
            g.waiting.clear();
        }
        particle_effect_t* now = g.handle.is_valid() ? data_edit::value_of(g.handle).as<particle_effect_t>() : nullptr;
        const data_asset_t* asset = now ? assets::get(asset_t<data_asset_t>{g.handle}) : nullptr;
        if (!now || !asset)
        {
            g.value = nullptr;
            return false;
        }
        bool same = now == g.value && g.version == asset->version && g.library == nodes::library().version;
        g.value = now;
        same = same && g.played == played_versions();
        if (!same) { refresh(); }
        return true;
    }

    particle_effect_t& value() { return *g.value; }

    void watch(world_t& world) { history::watch(world, target()); }

    void edited(world_t& world, std::string_view label)
    {
        keep_places();
        data_edit::store(g.handle);
        history::edited(world, target(), label);
        refresh();
    }

    // --- what is there

    found_t find(u32 id)
    {
        const auto it = g.found.find(id);
        return it != g.found.end() ? it->second : found_t{};
    }

    nodes::node_t* node_of(u32 id)
    {
        const found_t f = find(id);
        if (f.kind == kind_e::NODE) { return &g.value->nodes[f.index]; }
        if (f.kind != kind_e::STEP) { return nullptr; }
        return &(g.value->emitters[f.index].*detail::lists()[f.list].steps)[f.step];
    }

    std::string label_of(u32 id)
    {
        const found_t f = find(id);
        if (const nodes::node_t* node = node_of(id))
        {
            const nodes::def_t* def = def_of(*node);
            return def ? def->label : node->type;
        }
        if (const std::string* name = name_of(id); name && !name->empty()) { return *name; }
        const std::string number = " " + std::to_string(f.index + 1);
        if (f.kind == kind_e::EMITTER) { return "Emitter" + number; }
        if (f.kind == kind_e::INPUT) { return "Exposed Value" + number; }
        if (f.kind == kind_e::GROUP) { return "Group" + number; }
        if (f.kind != kind_e::CHILD) { return {}; }
        const asset_handle_t played = g.value->effects[f.index].effect.handle;
        if (!played.is_valid()) { return "Effect" + number; }
        const std::string path = assets::path_of(played);
        const std::string_view file = widgets::asset_file_name(path);
        return std::string(file.substr(0, file.find_last_of('.')));
    }

    std::string* name_of(u32 id)
    {
        const found_t f = find(id);
        switch (f.kind)
        {
        case kind_e::EMITTER: return &g.value->emitters[f.index].name;
        case kind_e::CHILD: return &g.value->effects[f.index].name;
        case kind_e::INPUT: return &g.value->inputs[f.index].name;
        case kind_e::GROUP: return &g.value->groups[f.index].name;
        default: return nullptr;
        }
    }

    std::string wrong_of(u32 id)
    {
        std::string out;
        for (const nodes::issue_t& i : particle_edit::check(g.handle, *g.value))
        {
            if (i.node == id) { out += (out.empty() ? "" : "\n") + i.text; }
        }
        return out;
    }

    // --- places

    vec2 place_of(u32 id)
    {
        if (g.stacked)
        {
            if (const auto it = g.places.find(id); it != g.places.end()) { return it->second; }
        }
        const vec2* at = at_of(*g.value, find(id));
        return at ? *at : vec2{};
    }

    bool needs_places()
    {
        if (!g.stacked) { return false; }
        bool all = true;
        each(*g.value,
             [&all](const found_t& f, u32 id) { all = all && (!has_place(f.kind) || g.places.contains(id)); });
        return !all;
    }

    void show_arranged(canvas_t& canvas) { g.places = arranged(canvas); }

    void arrange(world_t& world, canvas_t& canvas)
    {
        const std::unordered_map<u32, vec2> places = arranged(canvas);
        change(world, "Arrange",
               [&places](particle_effect_t& effect)
               {
                   each(effect,
                        [&](const found_t& f, u32 id)
                        {
                            vec2* at = at_of(effect, f);
                            const auto to = places.find(id);
                            if (at && to != places.end()) { *at = to->second; }
                        });
               });
    }

    // --- links

    canvas_pin_t input_pin(u32 id, std::string_view name) { return {id, hash_string(name), false}; }
    canvas_pin_t output_pin(u32 id, std::string_view name) { return {id, hash_string(name), true}; }

    const nodes::link_t* link_to(u32 id, std::string_view input)
    {
        const auto it = std::ranges::find_if(g.value->links,
                                             [&](const nodes::link_t& l) { return l.to == id && l.input == input; });
        return it != g.value->links.end() ? &*it : nullptr;
    }

    canvas_link_t shown_link(const nodes::link_t& link)
    { return {output_pin(link.from, link.output), input_pin(link.to, link.input)}; }

    type_e type_of(u32 id, std::string_view output)
    {
        const std::optional<end_t> end = end_of(output_pin(id, output));
        if (!end) { return type_e::ANY; }
        return end->type == type_e::ANY ? any_of(id) : end->type;
    }

    type_e any_of(u32 id)
    {
        // while it is looked at: a circle ends here
        const auto [known, first] = g.widths.emplace(id, 1u);
        if (!first) { return nodes::floats(known->second); }
        const nodes::node_t* node = node_of(id);
        const nodes::def_t* def = node ? def_of(*node) : nullptr;
        if (!def) { return type_e::FLOAT; }
        u32 widest = 1;
        for (const nodes::pin_t& p : def->inputs)
        {
            const nodes::link_t* l = p.type == type_e::ANY ? link_to(id, p.member.name) : nullptr;
            if (l) { widest = std::max(widest, nodes::width(type_of(l->from, l->output))); }
        }
        g.widths[id] = widest;
        return nodes::floats(widest);
    }

    bool fits(const canvas_link_t& link)
    {
        const std::optional<end_t> from = end_of(link.from);
        const std::optional<end_t> to = end_of(link.to);
        if (!from || !to) { return false; }
        return type_fits(from->type == type_e::ANY ? any_of(link.from.node) : from->type, to->type);
    }

    std::string refuses(const canvas_link_t& link)
    {
        const std::optional<nodes::link_t> l = named(link);
        if (!l) { return "Nothing to link there"; }
        std::unordered_set<u32> seen;
        if (made_from(*g.value, l->from, l->to, seen)) { return "It would go in a circle"; }

        // what the compiler has against it now and did not before
        const std::vector<nodes::issue_t> before = particle_edit::issues_of(*g.value);
        particle_effect_t with = *g.value;
        put_link(with, *l);
        for (const nodes::issue_t& i : particle_edit::issues_of(with))
        {
            const auto same = [&i](const nodes::issue_t& b) { return b.node == i.node && b.text == i.text; };
            if (std::ranges::none_of(before, same)) { return i.text; }
        }
        return {};
    }

    bool takes(u32 step, const node_canvas::place_t& place)
    {
        const nodes::node_t* node = node_of(step);
        if (!node || find(place.node).kind != kind_e::EMITTER) { return false; }
        const nodes::def_t* def = def_of(*node);
        return !def || detail::works_in(*def, place.list);
    }

    void link(world_t& world, const std::optional<canvas_link_t>& link, const std::optional<canvas_link_t>& off)
    {
        const std::optional<nodes::link_t> added = link ? named(*link) : std::nullopt;
        if (!added && !off) { return; }
        change(world, added ? "Link" : "Unlink",
               [&](particle_effect_t& effect)
               {
                   if (off)
                   {
                       std::erase_if(effect.links, [&off](const nodes::link_t& l) { return is_link_to(l, off->to); });
                   }
                   if (!added) { return; }
                   put_link(effect, *added);
                   start_some(effect, *added);
               });
    }

    void reset_value(world_t& world, const canvas_pin_t& input)
    {
        const found_t f = find(input.node);
        change(world, "Reset " + label_of(input.node),
               [&](particle_effect_t& effect)
               {
                   std::vector<nodes::value_t>* values =
                       f.kind == kind_e::CHILD ? &effect.effects[f.index].values : nullptr;
                   if (nodes::node_t* node = node_of(input.node)) { values = &node->values; }
                   if (values)
                   {
                       std::erase_if(*values,
                                     [&input](const nodes::value_t& v) { return hash_string(v.input) == input.name; });
                       return;
                   }
                   if (f.kind != kind_e::EMITTER) { return; }
                   const particle_emitter_t defaults;
                   const reflection::ref_t emitter = reflection::ref_of(effect.emitters[f.index]);
                   for (const reflection::field_t& field : emitter.type->fields)
                   {
                       if (hash_string(field.name) != input.name) { continue; }
                       field.type->ops.assign(emitter.field(field).data,
                                              reflection::cref_of(defaults).field(field).data);
                   }
               });
    }

    // --- more and less

    u32 add_emitter(world_t& world, vec2 at, const std::optional<canvas_pin_t>& by)
    {
        const std::optional<end_t> from = by && by->output ? end_of(*by) : std::nullopt;
        u32 id = 0;
        change(world, "Add Emitter",
               [&](particle_effect_t& effect)
               {
                   id = last_id(effect) + 1;
                   particle_emitter_t& e = effect.emitters.emplace_back();
                   e.id = id;
                   e.at = at;
                   if (!from || from->type != type_e::EVENT) { return; }
                   const nodes::link_t link = {by->node, from->name, id, std::string(detail::STARTED_BY)};
                   put_link(effect, link);
                   start_some(effect, link);
               });
        return id;
    }

    u32 add_child(world_t& world, vec2 at)
    {
        u32 id = 0;
        change(world, "Add Effect",
               [&](particle_effect_t& effect)
               {
                   id = last_id(effect) + 1;
                   particle_child_t& c = effect.effects.emplace_back();
                   c.id = id;
                   c.at = at;
               });
        return id;
    }

    u32 add_input(world_t& world, nodes::input_e type, vec2 at)
    {
        u32 id = 0;
        change(world, "Add Exposed Value",
               [&](particle_effect_t& effect)
               {
                   id = last_id(effect) + 1;
                   nodes::input_t i;
                   i.id = id;
                   i.at = at;
                   i.name = free_name(effect, "value");
                   i.type = type;
                   if (type == nodes::input_e::COLOR) { i.number = {1.0f, 1.0f, 1.0f, 1.0f}; }
                   effect.inputs.push_back(std::move(i));
               });
        return id;
    }

    u32 expose(world_t& world, const canvas_pin_t& input, vec2 at)
    {
        const std::optional<end_t> end = end_of(input);
        if (!end || input.output || end->type == type_e::EVENT) { return 0; }
        const found_t f = find(input.node);

        nodes::input_t made;
        const std::vector<nodes::value_t>* values = nullptr;
        if (end->exposed)
        {
            made = *end->exposed;
            made.former.clear();
            values = &g.value->effects[f.index].values;
        }
        else if (end->def)
        {
            const shader_member_t& m = end->def->member;
            made.type = node_edit::exposed_as(*end->def, end->type == type_e::ANY ? any_of(input.node) : end->type);
            made.tooltip = m.tooltip;
            made.range = {m.range_min, m.range_max};
            made.number = end->def->initial;
            values = &node_of(input.node)->values;
        }
        else
        {
            const reflection::ref_t emitter = reflection::ref_of(g.value->emitters[f.index]);
            for (const reflection::field_t& field : emitter.type->fields)
            {
                if (field.name != end->name) { continue; }
                const reflection::ref_t v = emitter.field(field);
                if (const f32* number = v.as<f32>()) { made.number.x = *number; }
                if (const u32* number = v.as<u32>())
                {
                    made.number.x = static_cast<f32>(*number);
                    made.type = nodes::input_e::WHOLE;
                }
                if (const char* tooltip = reflection::tooltip_of(field)) { made.tooltip = tooltip; }
            }
        }
        if (const nodes::value_t* set = values ? nodes::find(*values, end->name) : nullptr)
        {
            if (set->set.has(nodes::value_t::NUMBER)) { made.number = set->number; }
            made.texture = set->texture;
            made.curve = set->curve;
            made.gradient = set->gradient;
        }
        if (made.type == nodes::input_e::COLOR && end->type == type_e::FLOAT3) { made.number.w = 1.0f; }

        change(world, "Expose " + node_edit::label_of(end->name),
               [&](particle_effect_t& effect)
               {
                   made.id = last_id(effect) + 1;
                   made.at = at;
                   made.name = free_name(effect, end->name);
                   put_link(effect, {made.id, std::string(nodes::RESULT), input.node, end->name});
                   effect.inputs.push_back(made);
               });
        return made.id;
    }

    bool would_link(const nodes::def_t& def, const canvas_pin_t& pin)
    {
        const std::optional<end_t> end = end_of(pin);
        if (!end) { return false; }
        if (!pin.output) { return fitting(def.outputs, end->type, true) != nullptr; }
        return fitting(def.inputs, end->type == type_e::ANY ? any_of(pin.node) : end->type, false) != nullptr;
    }

    u32 add_node(world_t& world, const std::string& type, vec2 at, const std::optional<canvas_pin_t>& pin)
    {
        const nodes::def_t* def = nodes::library().find(type);
        if (!def) { return 0; }
        const std::optional<end_t> end = pin ? end_of(*pin) : std::nullopt;
        const nodes::pin_t* own = nullptr;
        if (end && pin->output)
        {
            own = fitting(def->inputs, end->type == type_e::ANY ? any_of(pin->node) : end->type, false);
        }
        else if (end) { own = fitting(def->outputs, end->type, true); }

        u32 id = 0;
        change(world, "Add " + def->label,
               [&](particle_effect_t& effect)
               {
                   id = last_id(effect) + 1;
                   nodes::node_t node;
                   node.id = id;
                   node.type = type;
                   node.at = at;
                   effect.nodes.push_back(std::move(node));
                   if (!own) { return; }
                   if (pin->output) { put_link(effect, {pin->node, end->name, id, own->member.name}); }
                   else
                   {
                       put_link(effect, {id, own->member.name, pin->node, end->name});
                   }
               });
        return id;
    }

    u32 add_step(world_t& world, u32 emitter, u32 list, const std::string& type)
    {
        const found_t f = find(emitter);
        const nodes::def_t* def = nodes::library().find(type);
        if (f.kind != kind_e::EMITTER || !def) { return 0; }
        u32 id = 0;
        change(world, "Add " + def->label,
               [&](particle_effect_t& effect)
               {
                   id = last_id(effect) + 1;
                   nodes::node_t node;
                   node.id = id;
                   node.type = type;
                   (effect.emitters[f.index].*detail::lists()[list].steps).push_back(std::move(node));
               });
        return id;
    }

    void move(world_t& world, std::span<const u32> ids, vec2 by, u32 into)
    {
        change(world, of_these("Move", ids),
               [&](particle_effect_t& effect)
               {
                   nodes::group_t* to = find(into).kind == kind_e::GROUP ? &effect.groups[find(into).index] : nullptr;
                   for (const u32 id : ids)
                   {
                       vec2* at = at_of(effect, find(id));
                       if (!at) { continue; }
                       *at = {at->x + by.x, at->y + by.y};
                       const nodes::group_t* own = group_of(effect, id);
                       // moved with its whole group
                       const bool stays = own && std::ranges::find(ids, own->id) != ids.end();
                       if (!to || own == to || stays) { continue; }
                       leave_group(effect, id);
                       to->nodes.push_back(id);
                   }
                   drop_empty_groups(effect);
               });
    }

    u32 group(world_t& world, std::span<const u32> ids)
    {
        std::vector<u32> nodes;
        for (const u32 id : ids)
        {
            if (has_place(find(id).kind)) { nodes.push_back(id); }
        }
        if (nodes.empty()) { return 0; }
        u32 made = 0;
        change(world, "Group",
               [&](particle_effect_t& effect)
               {
                   for (const u32 id : nodes) { leave_group(effect, id); }
                   drop_empty_groups(effect);
                   made = last_id(effect) + 1;
                   effect.groups.push_back({.id = made, .nodes = std::move(nodes)});
               });
        return made;
    }

    void ungroup(world_t& world, std::span<const u32> ids)
    {
        change(world, "Ungroup",
               [&](particle_effect_t& effect)
               {
                   std::vector<u32> frames;
                   for (const u32 id : ids)
                   {
                       if (find(id).kind == kind_e::GROUP) { frames.push_back(id); }
                   }
                   std::erase_if(effect.groups, [&frames](const nodes::group_t& one)
                                 { return std::ranges::find(frames, one.id) != frames.end(); });
                   // the nodes of one that went are free already
                   if (frames.empty())
                   {
                       for (const u32 id : ids) { leave_group(effect, id); }
                   }
                   drop_empty_groups(effect);
               });
    }

    bool is_grouped(u32 id) { return find(id).kind == kind_e::GROUP || (g.value && group_of(*g.value, id) != nullptr); }

    void move_step(world_t& world, u32 step, const node_canvas::place_t& to)
    {
        const found_t f = find(step);
        const found_t emitter = find(to.node);
        if (f.kind != kind_e::STEP || !takes(step, to)) { return; }
        const bool same = emitter.index == f.index && to.list == f.list;
        const u32 at = to.index - (same && to.index > f.step ? 1 : 0);
        if (same && at == f.step) { return; }
        change(world, "Move " + label_of(step),
               [&](particle_effect_t& effect)
               {
                   auto& from = effect.emitters[f.index].*detail::lists()[f.list].steps;
                   nodes::node_t node = std::move(from[f.step]);
                   from.erase(from.begin() + static_cast<std::ptrdiff_t>(f.step));
                   auto& steps = effect.emitters[emitter.index].*detail::lists()[to.list].steps;
                   steps.insert(steps.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(at, steps.size())),
                                std::move(node));
               });
    }

    void rename(world_t& world, u32 id, const std::string& name)
    {
        const std::string* now = name_of(id);
        if (!now || *now == name) { return; }
        const found_t f = find(id);
        const bool input = f.kind == kind_e::INPUT;
        if (input && name.empty()) { return; }
        change(world, "Rename " + label_of(id),
               [&](particle_effect_t& effect)
               {
                   if (!input)
                   {
                       *name_of(id) = name;
                       return;
                   }
                   // a name another one had is free, it goes to this one
                   nodes::input_t& i = effect.inputs[f.index];
                   std::string before = std::exchange(i.name, std::string());
                   std::vector<std::string> own = std::exchange(i.former, {});
                   const auto taken = std::ranges::find(effect.inputs, name, &nodes::input_t::name);
                   i.name = taken != effect.inputs.end() ? free_name(effect, name) : name;
                   for (nodes::input_t& other : effect.inputs) { std::erase(other.former, i.name); }
                   i.former = std::move(own);
                   i.former.push_back(std::move(before));
                   std::erase(i.former, i.name);
               });
    }

    void fold(world_t& world, u32 id, bool folded)
    {
        if (!node_of(id)) { return; }
        change(world, (folded ? "Fold " : "Unfold ") + label_of(id),
               [&](particle_effect_t&) { node_of(id)->folded = folded; });
    }

    void remove(world_t& world, std::span<const u32> ids, std::span<const canvas_pin_t> links)
    {
        if (ids.empty() && links.empty()) { return; }
        std::unordered_set<u32> gone(ids.begin(), ids.end());
        for (const u32 id : ids)
        {
            const found_t f = find(id);
            if (f.kind != kind_e::EMITTER) { continue; }
            for (const detail::list_t& l : detail::lists())
            {
                for (const nodes::node_t& n : g.value->emitters[f.index].*l.steps) { gone.insert(n.id); }
            }
        }
        change(world, ids.empty() ? "Unlink" : of_these("Delete", ids),
               [&](particle_effect_t& effect)
               {
                   const auto is_gone = [&gone](const auto& one) { return gone.contains(one.id); };
                   std::erase_if(effect.emitters, is_gone);
                   for (particle_emitter_t& e : effect.emitters)
                   {
                       for (const detail::list_t& l : detail::lists()) { std::erase_if(e.*l.steps, is_gone); }
                   }
                   std::erase_if(effect.nodes, is_gone);
                   std::erase_if(effect.effects, is_gone);
                   std::erase_if(effect.inputs, is_gone);
                   std::erase_if(effect.groups, is_gone);
                   for (const u32 id : gone) { leave_group(effect, id); }
                   drop_empty_groups(effect);
                   std::erase_if(effect.links,
                                 [&](const nodes::link_t& l)
                                 {
                                     const auto cut = [&l](const canvas_pin_t& p) { return is_link_to(l, p); };
                                     return gone.contains(l.from) || gone.contains(l.to) ||
                                            std::ranges::any_of(links, cut);
                                 });
               });
    }

    void copy(std::span<const u32> ids)
    {
        copied_t copied = copy_of(ids);
        if (!copied.empty()) { g_copied = std::move(copied); }
    }

    bool can_paste() { return !g_copied.empty(); }

    std::vector<u32> paste(world_t& world, vec2 at, std::span<const u32> selected)
    {
        const vec2 by = {std::round(at.x - g_copied.corner.x), std::round(at.y - g_copied.corner.y)};
        return put(world, "Paste", g_copied, by, selected);
    }

    std::vector<u32> duplicate(world_t& world, std::span<const u32> ids)
    { return put(world, of_these("Duplicate", ids), copy_of(ids), PASTED_BY, ids); }
} // namespace tau::editor::effect_edit
