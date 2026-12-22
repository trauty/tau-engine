#include "tau/ui/instance.h"

#include "tau/assets/data.h"
#include "tau/assets/font.h"
#include "tau/assets/texture.h"
#include "tau/components/ui.h"
#include "tau/ecs.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/ui/document.h"
#include "tau/ui/draw_list.h"
#include "tau/ui/layout.h"
#include "tau/ui/text.h"
#include "tau/ui/ui_internal.h"
#include "tau/world.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

namespace tau::ui
{
    namespace
    {
        using namespace detail;

        // documents within documents: one that holds itself ends here
        constexpr u32 MAX_NESTED = 16;

        // FNV goes on where the scope's name ended: hash_string("scope/name")
        u32 path_of(u32 scope, std::string_view name)
        {
            if (scope == 0) { return hash_string(name); }
            u32 hash = (scope ^ u32('/')) * 16777619u;
            for (const char c : name) { hash = (hash ^ static_cast<u8>(c)) * 16777619u; }
            return hash;
        }

        struct field_span_t
        {
            u32 offset = 0;
            u32 size = 0;
        };

        // a group's fields by their place, as its set_fields_t counts them
        template <typename G>
        const std::vector<field_span_t>& fields_of()
        {
            static_assert(std::is_trivially_copyable_v<G>);
            static const std::vector<field_span_t> fields = []
            {
                std::vector<field_span_t> out;
                for (const reflection::field_t& f : reflection::type_of<G>()->fields)
                {
                    out.push_back({f.offset, f.type->size});
                }
                return out;
            }();
            return fields;
        }

        // what from sets, over to
        template <typename G>
        void merge(G& to, const G& from)
        {
            const std::vector<field_span_t>& fields = fields_of<G>();
            for (u64 bits = from.set.bits; bits != 0; bits &= bits - 1)
            {
                const field_span_t& f = fields[static_cast<u32>(std::countr_zero(bits))];
                std::memcpy(reinterpret_cast<u8*>(&to) + f.offset, reinterpret_cast<const u8*>(&from) + f.offset,
                            f.size);
            }
            to.set.bits |= from.set.bits;
        }

        // the same fields set, to the same
        template <typename G>
        bool same(const G& a, const G& b)
        {
            if (a.set.bits != b.set.bits) { return false; }
            const std::vector<field_span_t>& fields = fields_of<G>();
            for (u64 bits = a.set.bits; bits != 0; bits &= bits - 1)
            {
                const field_span_t& f = fields[static_cast<u32>(std::countr_zero(bits))];
                if (std::memcmp(reinterpret_cast<const u8*>(&a) + f.offset, reinterpret_cast<const u8*>(&b) + f.offset,
                                f.size) != 0)
                {
                    return false;
                }
            }
            return true;
        }

        bool any(const style_t& s)
        { return s.layout.set.any() || s.box.set.any() || s.text.set.any() || s.effect.set.any(); }

        void merge(style_t& to, const style_t& from)
        {
            merge(to.layout, from.layout);
            merge(to.box, from.box);
            merge(to.text, from.text);
            merge(to.effect, from.effect);
        }

        struct content_fields_t
        {
            u32 text = 0;
            u32 image = 0;
            u32 value = 0;
            u32 visible = 0;
            u32 control = 0;
            u32 enabled = 0;
            u32 range = 0;
            u32 step = 0;
            u32 items = 0;
            u32 pointer = 0;
        };

        const content_fields_t& content_fields()
        {
            static const content_fields_t fields = []
            {
                const reflection::type_t& type = *reflection::type_of<content_t>();
                const auto index = [&type](std::string_view name)
                { return type.index_of(*type.field(hash_string(name))); };
                return content_fields_t{index("text"),    index("image"),   index("value"), index("visible"),
                                        index("control"), index("enabled"), index("range"), index("step"),
                                        index("items"),   index("pointer")};
            }();
            return fields;
        }

        void merge(content_t& to, const content_t& from)
        {
            const content_fields_t& f = content_fields();
            if (from.set.has(f.text)) { to.text = from.text; }
            if (from.set.has(f.image)) { to.image = from.image; }
            if (from.set.has(f.value)) { to.value = from.value; }
            if (from.set.has(f.visible)) { to.visible = from.visible; }
            if (from.set.has(f.control)) { to.control = from.control; }
            if (from.set.has(f.enabled)) { to.enabled = from.enabled; }
            if (from.set.has(f.range)) { to.range = from.range; }
            if (from.set.has(f.step)) { to.step = from.step; }
            if (from.set.has(f.items)) { to.items = from.items; }
            if (from.set.has(f.pointer)) { to.pointer = from.pointer; }
            to.set.bits |= from.set.bits;
        }

        std::vector<std::unique_ptr<shown_t>> g_shown;
        u32 g_next_id = 1;
        f32 g_scale = 1.0f;
        asset_t<font_t> g_default_font;

        void asset_roots(std::vector<asset_handle_t>& out)
        {
            if (g_default_font) { out.push_back(g_default_font); }
            for (const auto& s : g_shown)
            {
                if (s->document) { out.push_back(s->document); }
                for (const change_t& c : s->changes)
                {
                    if (c.content.image) { out.push_back(c.content.image); }
                    if (c.style) { out.push_back(c.style); }
                    if (c.own.text.font) { out.push_back(c.own.text.font); }
                }
            }
        }

        // the engine's, for texts without one
        void need_font()
        {
            if (g_default_font) { return; }
            g_default_font = assets::load_async<font_t>(DEFAULT_FONT_PATH);
            assets::add_roots(&asset_roots);
        }
    } // namespace

    namespace detail
    {
        std::vector<std::unique_ptr<shown_t>>& all_shown() { return g_shown; }

        shown_t* find(instance_t instance)
        {
            if (!instance) { return nullptr; }
            const auto it = std::ranges::find(g_shown, instance.id, &shown_t::id);
            return it != g_shown.end() ? it->get() : nullptr;
        }

        node_t* node_of(shown_t& s, const name_t& name)
        {
            const auto it = std::ranges::lower_bound(s.names, name.hash, {}, &named_t::path);
            if (it != s.names.end() && it->path == name.hash) { return &s.nodes[it->node]; }
            // not built yet: nothing is known to be missing
            if (!s.nodes.empty() && (s.dirty & BUILD) == 0 && !holds(s.warned, name.hash))
            {
                s.warned.push_back(name.hash);
                TAU_LOG_WARN("UI", "{} has no element '{}'", assets::path_of(s.document), name.text);
            }
            return nullptr;
        }

        change_t& change_of(shown_t& s, u32 path)
        {
            const auto it = std::ranges::find(s.changes, path, &change_t::path);
            return it != s.changes.end() ? *it : s.changes.emplace_back(change_t{.path = path});
        }

        u32 value_field() { return content_fields().value; }

        f32 part_of(const content_t& content)
        {
            const f32 way = content.range.y - content.range.x;
            return way != 0.0f ? std::clamp((content.value - content.range.x) / way, 0.0f, 1.0f) : 0.0f;
        }
    } // namespace detail

    namespace
    {
        // --- the document as a flat list

        // a CHOICE says which of its items it is
        void choose_text(content_t& content)
        {
            if (content.items.empty()) { return; }
            const f32 last = static_cast<f32>(content.items.size() - 1);
            content.text = content.items[static_cast<size_t>(std::clamp(content.value + 0.5f, 0.0f, last))];
        }

        struct builder_t
        {
            shown_t& s;

            struct active_t
            {
                u32 path = 0;
                const override_t* change = nullptr;
            };
            // the outer documents' first
            std::vector<active_t> overrides;
            bool too_deep = false;
            // the element's: some style changes with its control's state
            bool stateful = false;
            u32 item_path = 0;

            template <typename T>
            const T* read(data_ref_t<T> ref)
            {
                if (!ref) { return nullptr; }
                if (std::ranges::find(s.documents, ref.handle, &data_dep_t::asset) == s.documents.end())
                {
                    const data_asset_t* asset = assets::get(asset_t<data_asset_t>{ref.handle});
                    s.documents.push_back({ref, asset ? asset->version : 0});
                }
                return data::get(ref);
            }

            void take(style_t& to, const style_t& from)
            {
                merge(to, from);
                if (any(from)) { s.sources.push_back({&from, 0}); }
            }

            void add_style(style_t& to, data_ref_t<ui_style_t> ref)
            {
                const ui_style_t* chain[MAX_NESTED];
                u32 count = 0;
                for (const ui_style_t* at = read(ref); at; at = read(at->base))
                {
                    if (count == MAX_NESTED)
                    {
                        too_deep = true;
                        break;
                    }
                    chain[count++] = at;
                }
                while (count > 0)
                {
                    const ui_style_t& from = *chain[--count];
                    take(to, from.style);
                    for (const source_t& state : {
                             source_t{&from.on,       ON      },
                             source_t{&from.focused,  FOCUSED },
                             source_t{&from.pressed,  PRESSED },
                             source_t{&from.disabled, DISABLED}
                    })
                    {
                        if (!any(*state.values)) { continue; }
                        s.sources.push_back(state);
                        stateful = true;
                    }
                }
            }

            // the element: its part among controls, and the sources only where a state can change it
            void add_control(u32 index)
            {
                node_t& node = s.nodes[index];
                const u32 parent = node.parent;
                const control_e outer = parent != NONE ? s.nodes[parent].content.control : control_e::NONE;
                control_e& own = node.content.control;
                // parts without their control
                if ((own == control_e::LIST && outer != control_e::CHOICE) ||
                    (own == control_e::HANDLE && outer != control_e::SLIDER))
                {
                    own = control_e::NONE;
                }
                if (node.item != NONE && outer == control_e::LIST) { own = control_e::BUTTON; }

                node.control = parent != NONE ? s.nodes[parent].control : NONE;
                // a list's box is not the choice's
                if (own == control_e::LIST) { node.control = NONE; }
                if (own != control_e::NONE && own != control_e::LIST && own != control_e::HANDLE)
                {
                    node.control = static_cast<u32>(s.controls.size());
                    s.controls.push_back({.node = index, .key = node.path != 0 ? node.path : ~index});
                }
                if (own == control_e::CHOICE) { choose_text(node.content); }
                if (node.style.layout.scroll)
                {
                    node.scroll = static_cast<u32>(s.scrolls.size());
                    s.scrolls.push_back({.node = index, .key = node.path != 0 ? node.path : ~index});
                }
            }

            void add_item(const element_t& element, u32 list, u32 scope, u32 depth, u32 step, u32 item)
            {
                const u32 list_path = s.nodes[list].path != 0 ? s.nodes[list].path : scope;
                item_path = ui::item(name_t{{}, list_path}, item).hash;
                add(element, list, scope, depth, step, item);
            }

            void add(const element_t& element, u32 parent, u32 scope, u32 depth, u32 step, u32 item = NONE)
            {
                // the element, the root it is replaced by, that one's ...
                const element_t* chain[MAX_NESTED];
                u32 count = 0;
                for (const element_t* at = &element; at;)
                {
                    if (depth + count >= MAX_NESTED)
                    {
                        too_deep = true;
                        break;
                    }
                    chain[count++] = at;
                    const ui_document_t* inner = read(at->document);
                    at = inner ? &inner->root : nullptr;
                }
                if (count == 0) { return; }

                const u32 index = static_cast<u32>(s.nodes.size());
                const u32 path = item != NONE ? item_path : element.name.empty() ? 0 : path_of(scope, element.name);
                {
                    node_t& node = s.nodes.emplace_back();
                    node.parent = parent;
                    node.step = step;
                    node.path = path;
                    node.item = item;
                    node.first_source = static_cast<u32>(s.sources.size());
                    stateful = false;
                    for (u32 i = count; i-- > 0;)
                    {
                        add_style(node.style, chain[i]->style);
                        take(node.style, chain[i]->own);
                        merge(node.content, chain[i]->content);
                    }
                    if (path != 0)
                    {
                        s.names.push_back({path, index});
                        for (u32 i = static_cast<u32>(overrides.size()); i-- > 0;)
                        {
                            if (overrides[i].path != path) { continue; }
                            add_style(node.style, overrides[i].change->style);
                            take(node.style, overrides[i].change->own);
                            merge(node.content, overrides[i].change->content);
                        }
                        const auto c = std::ranges::find(s.changes, path, &change_t::path);
                        if (c != s.changes.end())
                        {
                            add_style(node.style, c->style);
                            merge(node.style, c->own);
                            merge(node.content, c->content);
                        }
                    }
                    node.own_text = node.style.text;
                    // a list in a CHOICE has the choice's items, an item its text
                    if (parent != NONE)
                    {
                        const content_t& outer = s.nodes[parent].content;
                        if (node.content.control == control_e::LIST && outer.control == control_e::CHOICE)
                        {
                            node.content.items = outer.items;
                            node.content.set.add(content_fields().items);
                        }
                        if (item != NONE) { node.content.text = outer.items[item]; }
                    }
                    add_control(index);
                    if (stateful && node.control != NONE)
                    {
                        node.source_count = static_cast<u32>(s.sources.size()) - node.first_source;
                    }
                    else
                    {
                        s.sources.resize(node.first_source);
                    }
                }

                const u32 inner_scope = path != 0 ? path : scope;
                const bool repeats = s.nodes[index].content.control != control_e::CHOICE &&
                                     s.nodes[index].content.set.has(content_fields().items);
                bool first = true;
                const size_t outer = overrides.size();
                for (u32 i = 0; i < count; i++)
                {
                    for (const override_t& o : chain[i]->overrides)
                    {
                        overrides.push_back({path_of(inner_scope, o.element), &o});
                    }
                }
                for (u32 i = count; i-- > 0;)
                {
                    for (u32 place = 0; place < chain[i]->children.size(); place++)
                    {
                        const element_t& child = chain[i]->children[place];
                        const u32 at = child_step(i, place);
                        const u32 names = i > 0 || item != NONE ? inner_scope : scope;
                        if (repeats && first)
                        {
                            const u32 times = static_cast<u32>(s.nodes[index].content.items.size());
                            for (u32 k = 0; k < times; k++) { add_item(child, index, names, depth + count, at, k); }
                        }
                        else
                        {
                            add(child, index, names, depth + count, at);
                        }
                        first = false;
                    }
                }
                overrides.resize(outer);
                s.nodes[index].end = static_cast<u32>(s.nodes.size());
            }
        };

        void build(shown_t& s)
        {
            s.documents.clear();
            s.nodes.clear();
            s.names.clear();
            s.sources.clear();
            s.controls.clear();
            const std::vector<scroll_t> scrolled = std::move(s.scrolls);
            s.scrolls.clear();
            s.recheck = true;
            s.builds++;
            builder_t b{.s = s};
            const ui_document_t* document = b.read(s.document);
            if (!document) { return; }

            s.modal = document->modal;
            s.reference = {std::max(document->reference.x, 1.0f), std::max(document->reference.y, 1.0f)};
            b.add(document->root, NONE, 0, 0, 0);
            // the first of a name in document order stays the first
            std::ranges::stable_sort(s.names, {}, &named_t::path);
            for (scroll_t& scroll : s.scrolls)
            {
                const auto before = std::ranges::find(scrolled, scroll.key, &scroll_t::key);
                if (before == scrolled.end()) { continue; }
                scroll.at = before->at;
                scroll.target = before->target;
            }
            // 0: no element's path
            if (b.too_deep && !holds(s.warned, 0u))
            {
                s.warned.push_back(0);
                TAU_LOG_ERROR("UI", "{}: documents or styles more than {} deep, does one hold itself?",
                              assets::path_of(s.document), MAX_NESTED);
            }
        }

        // --- texts and layout

        bool lays_out_as(const text_style_t& a, const text_style_t& b)
        {
            return a.font == b.font && a.size == b.size && a.align == b.align && a.line_spacing == b.line_spacing &&
                   a.letter_spacing == b.letter_spacing && a.max_lines == b.max_lines &&
                   a.fixed_digits == b.fixed_digits;
        }

        // it and all below it take their text values again
        void inherit_from(shown_t& s, u32 index)
        {
            s.inherit_first = std::min(s.inherit_first, index);
            s.inherit_end = std::max(s.inherit_end, s.nodes[index].end);
            s.dirty |= INHERIT;
        }

        void inherit(shown_t& s)
        {
            for (u32 i = s.inherit_first; i < s.inherit_end; i++)
            {
                node_t& node = s.nodes[i];
                text_style_t text = node.parent != NONE ? s.nodes[node.parent].style.text : text_style_t{};
                merge(text, node.own_text);
                if (!lays_out_as(node.style.text, text))
                {
                    node.text_changed = true;
                    s.dirty |= LAYOUT;
                }
                node.style.text = text;
            }
            s.dirty |= QUADS;
        }

        const font_t* font_of(const node_t& node)
        { return assets::get(node.style.text.font ? node.style.text.font : g_default_font); }

        void lay_text(shown_t& s, node_t& node, f32 width)
        {
            node.text_changed = false;
            node.text_width = width;
            const font_t* font = font_of(node);
            if (!font)
            {
                node.text.glyphs.clear();
                node.text.lines.clear();
                node.text.extent = {};
                return;
            }
            const text_style_t& t = node.style.text;
            layout_text(*font, node.content.text,
                        {.size = std::max(t.size * s.scale, 1.0f),
                         .width = width,
                         .align = t.align,
                         .line_spacing = t.line_spacing,
                         .letter_spacing = t.letter_spacing,
                         .max_lines = t.max_lines,
                         .fixed_digits = t.fixed_digits},
                        node.text);
        }

        f32 text_height(void* user, u32 item, f32 width)
        {
            shown_t& s = *static_cast<shown_t*>(user);
            node_t& node = s.nodes[item];
            // one pixel is as narrow as it gets; 0 would not wrap
            const f32 wrapped = width + 0.5f < node.text_whole.x ? std::max(width, 1.0f) : 0.0f;
            if (node.text_width != wrapped) { lay_text(s, node, wrapped); }
            return node.text.extent.y;
        }

        length_t scaled(length_t length, f32 scale)
        { return {length.unit, length.unit == unit_e::PIXELS ? length.value * scale : length.value}; }

        // list: this one, though it is a CHOICE's
        void make_items(shown_t& s, u32 first, u32 end, u32 list)
        {
            const f32 k = s.scale;
            for (u32 i = first; i < end; i++)
            {
                node_t& node = s.nodes[i];
                const layout_style_t& l = node.style.layout;
                layout_item_t& it = s.items[i];
                if (!node.content.visible || (node.content.control == control_e::LIST && i != list))
                {
                    for (; i < node.end; i++) { s.items[i] = {.end = s.nodes[i].end, .hidden = true}; }
                    i--;
                    continue;
                }
                const bool handle = node.content.control == control_e::HANDLE;
                it = {
                    .end = node.end,
                    .wraps = !node.content.text.empty(),
                    .scrolls = l.scroll,
                    .stack = node.content.control == control_e::SLIDER ? stack_e::OVERLAY : l.stack,
                    .justify = l.justify,
                    .align = l.align,
                    .gap = l.gap * k,
                    .size = {scaled(l.width, k), scaled(l.height, k)},
                    .pad_low = {l.padding.x * k, l.padding.y * k},
                    .pad_high = {l.padding.z * k, l.padding.w * k},
                    .least = {l.min_size.x * k, l.min_size.y * k},
                    .most = {l.max_size.x * k, l.max_size.y * k},
                    .anchor = {handle ? part_of(s.nodes[node.parent].content) : l.anchor.x, l.anchor.y},
                    .offset = {l.offset.x * k, l.offset.y * k},
                };
                if (it.wraps)
                {
                    if (node.text_changed)
                    {
                        lay_text(s, node, 0.0f);
                        node.text_whole = node.text.extent;
                    }
                    it.content = node.text_whole;
                }
                if (const texture_t* image = node.content.image ? assets::get(node.content.image) : nullptr)
                {
                    it.content.x = std::max(it.content.x, static_cast<f32>(image->width) * k);
                    it.content.y = std::max(it.content.y, static_cast<f32>(image->height) * k);
                }
            }
        }

        // under its choice where there is room, else over it
        void lay_list(shown_t& s, u32 list)
        {
            const layout_item_t& choice = s.items[s.nodes[list].parent];
            make_items(s, list, s.nodes[list].end, list);
            layout_item_t& it = s.items[list];
            const vec2 offset = it.offset;
            const rect_t from = whole_pixels(choice);
            vec2 moved;
            for (u32 up = s.nodes[list].parent; up != NONE; up = s.nodes[up].parent)
            {
                if (s.nodes[up].scroll == NONE || up == s.nodes[list].parent) { continue; }
                moved[s.items[up].stack == stack_e::ROW ? 0 : 1] += s.scrolls[s.nodes[up].scroll].at;
            }
            const f32 above = from.min.y - moved.y - offset.y;
            const f32 below = s.extent.y - (from.max.y - moved.y + offset.y);

            it.least.x = std::max(it.least.x, from.max.x - from.min.x);
            if (it.scrolls)
            {
                const f32 room = std::max(std::max(above, below), it.least.y);
                it.most.y = it.most.y > 0.0f ? std::min(it.most.y, room) : room;
            }
            it.anchor = {};
            it.offset = {};
            detail::layout(s.items, list, s.extent, &text_height, &s);

            const vec2 size = it.extent;
            const bool up = size.y > below && above > below;
            const vec2 at = {
                std::clamp(from.min.x + offset.x, moved.x, std::max(s.extent.x - size.x + moved.x, moved.x)),
                up ? from.min.y - offset.y - size.y : from.max.y + offset.y};
            for (u32 i = list; i < s.nodes[list].end; i++) { s.items[i].at = s.items[i].at + at; }
        }

        f32 room_of(const shown_t& s, const scroll_t& scroll)
        {
            const rect_t in = inside_of(s.items[scroll.node]);
            const u32 a = s.items[scroll.node].stack == stack_e::ROW ? 0 : 1;
            return std::max(in.max[a] - in.min[a], 0.0f);
        }

        void set_scrolls(shown_t& s)
        {
            for (scroll_t& scroll : s.scrolls)
            {
                const layout_item_t& it = s.items[scroll.node];
                if (it.hidden) { continue; }
                const u32 a = it.stack == stack_e::ROW ? 0 : 1;
                scroll.most = std::max(std::round(it.length - (it.extent[a] - it.pad_low[a] - it.pad_high[a])), 0.0f);
                scroll.at = std::clamp(scroll.at, 0.0f, scroll.most);
                scroll.target = std::clamp(scroll.target, 0.0f, scroll.most);
            }
        }

        void lay_out(shown_t& s)
        {
            ZoneScopedN("UI layout");
            s.items.resize(s.nodes.size());
            if (s.items.empty()) { return; }
            make_items(s, 0, static_cast<u32>(s.nodes.size()), NONE);
            layout_item_t& root = s.items[0];
            for (length_t& size : root.size)
            {
                if (size.unit == unit_e::AUTO) { size = grow(); }
            }
            detail::layout(s.items, 0, s.extent, &text_height, &s);
            if (const u32 list = open_list(s); list != NONE && !s.items[s.nodes[list].parent].hidden)
            {
                lay_list(s, list);
            }
            set_scrolls(s);
        }

        // --- quads

        // a width that is there is seen
        f32 line_width(f32 width, f32 scale) { return width > 0.0f ? std::max(std::round(width * scale), 1.0f) : 0.0f; }

        vec4 times(vec4 v, f32 k) { return {v.x * k, v.y * k, v.z * k, v.w * k}; }

        // where the image lies in the box, and which part of it
        void fit_image(fit_e fit, const texture_t& image, rect_t& rect, rect_t& uv)
        {
            const vec2 box = {rect.max.x - rect.min.x, rect.max.y - rect.min.y};
            if (fit == fit_e::STRETCH || image.width <= 0 || image.height <= 0 || box.x <= 0.0f || box.y <= 0.0f)
            {
                return;
            }
            const vec2 per = {box.x / static_cast<f32>(image.width), box.y / static_cast<f32>(image.height)};
            const f32 k = fit == fit_e::CONTAIN ? std::min(per.x, per.y) : std::max(per.x, per.y);
            // the image's size over the box's
            const vec2 part = {k / per.x, k / per.y};
            if (fit == fit_e::CONTAIN)
            {
                const vec2 edge = {std::round(box.x * (1.0f - part.x) * 0.5f),
                                   std::round(box.y * (1.0f - part.y) * 0.5f)};
                rect = {
                    {rect.min.x + edge.x, rect.min.y + edge.y},
                    {rect.max.x - edge.x, rect.max.y - edge.y}
                };
                return;
            }
            const vec2 cut = {(1.0f - 1.0f / part.x) * 0.5f, (1.0f - 1.0f / part.y) * 0.5f};
            uv = {
                {cut.x,        cut.y       },
                {1.0f - cut.x, 1.0f - cut.y}
            };
        }

        void draw_box(shown_t& s, const node_t& node, const rect_t& rect)
        {
            const box_style_t& b = node.style.box;
            const f32 k = s.scale;
            const vec4 radii = times(b.radii, k);
            const f32 border = line_width(b.border, k);
            if (b.shadow_color.w > 0.0f)
            {
                const vec2 o = {b.shadow_offset.x * k, b.shadow_offset.y * k};
                s.list.box({
                    .rect = {{rect.min.x + o.x, rect.min.y + o.y}, {rect.max.x + o.x, rect.max.y + o.y}},
                    .color = color_t::from(b.shadow_color),
                    .radii = radii,
                    .blur = b.shadow_blur * k,
                });
            }
            if (b.color.w > 0.0f || (border > 0.0f && b.border_color.w > 0.0f))
            {
                s.list.box({
                    .rect = rect,
                    .color = color_t::from(b.color),
                    .radii = radii,
                    .border = border,
                    .border_color = color_t::from(b.border_color),
                });
            }

            const rect_t inside = {
                {rect.min.x + border, rect.min.y + border},
                {rect.max.x - border, rect.max.y - border}
            };
            const vec4 inner = {std::max(radii.x - border, 0.0f), std::max(radii.y - border, 0.0f),
                                std::max(radii.z - border, 0.0f), std::max(radii.w - border, 0.0f)};
            const texture_t* image = node.content.image ? assets::get(node.content.image) : nullptr;
            if (image && b.image_color.w > 0.0f)
            {
                box_t box = {.rect = inside,
                             .color = color_t::from(b.image_color),
                             .radii = inner,
                             .texture = node.content.image};
                fit_image(b.image_fit, *image, box.rect, box.uv);
                s.list.box(box);
            }
            if (const f32 part = part_of(node.content); b.fill_color.w > 0.0f && part > 0.0f)
            {
                rect_t filled = inside;
                filled.max.x = filled.min.x + (inside.max.x - inside.min.x) * part;
                s.list.box({.rect = filled, .color = color_t::from(b.fill_color), .radii = inner});
            }
        }

        void draw_text(shown_t& s, const node_t& node, const layout_item_t& it, const rect_t& rect)
        {
            const font_t* font = font_of(node);
            if (!font || node.text.glyphs.empty()) { return; }
            const text_style_t& t = node.style.text;
            const f32 k = s.scale;
            const vec2 room = {rect.max.x - rect.min.x - it.pad_low.x - it.pad_high.x,
                               rect.max.y - rect.min.y - it.pad_low.y - it.pad_high.y};
            const f32 across = t.align == text_align_e::LEFT ? 0.0f : t.align == text_align_e::CENTER ? 0.5f : 1.0f;
            const f32 down = t.side == text_side_e::TOP ? 0.0f : t.side == text_side_e::CENTER ? 0.5f : 1.0f;
            // a wrapped one is aligned in its width already
            const f32 width = node.text_width > 0.0f ? node.text_width : node.text.extent.x;
            const vec2 at = {std::round(rect.min.x + it.pad_low.x + (room.x - width) * across),
                             std::round(rect.min.y + it.pad_low.y + (room.y - node.text.extent.y) * down)};
            s.list.text(*font, node.text, at,
                        {
                            .color = color_t::from(t.color),
                            .outline = t.outline * k,
                            .outline_color = color_t::from(t.outline_color),
                            .shadow_offset = {t.shadow_offset.x * k, t.shadow_offset.y * k},
                            .shadow_blur = t.shadow_blur * k,
                            .shadow_color = color_t::from(t.shadow_color),
            });
        }

        // the element's effect within the state around it
        state_t effect_of(const shown_t& s, u32 index, const state_t& parent)
        {
            const effect_style_t& e = s.nodes[index].style.effect;
            const rect_t rect = whole_pixels(s.items[index]);
            const vec2 centre = {(rect.min.x + rect.max.x) * 0.5f, (rect.min.y + rect.max.y) * 0.5f};
            const f32 c = std::cos(e.rotation) * e.scale;
            const f32 n = std::sin(e.rotation) * e.scale;
            const auto turned = [&parent](vec2 v)
            {
                return vec2{parent.axis_x.x * v.x + parent.axis_y.x * v.y,
                            parent.axis_x.y * v.x + parent.axis_y.y * v.y};
            };

            state_t out;
            out.axis_x = turned({c, n});
            out.axis_y = turned({-n, c});
            out.offset = through(parent, {centre.x + e.offset.x * s.scale - c * centre.x + n * centre.y,
                                          centre.y + e.offset.y * s.scale - n * centre.x - c * centre.y});
            out.opacity = parent.opacity * std::clamp(e.opacity, 0.0f, 1.0f);
            out.clip = parent.clip;
            return out;
        }

        // the state around it, ending at its inside; turned: at the upright box around that
        state_t clip_of(const shown_t& s, u32 index, const state_t& parent)
        {
            const rect_t in = inside_of(s.items[index]);
            vec2 low = {1e9f, 1e9f};
            vec2 high = {-1e9f, -1e9f};
            for (const vec2 corner : {
                     in.min, vec2{in.max.x, in.min.y},
                      in.max, vec2{in.min.x, in.max.y}
            })
            {
                const vec2 p = through(parent, corner);
                low = {std::min(low.x, p.x), std::min(low.y, p.y)};
                high = {std::max(high.x, p.x), std::max(high.y, p.y)};
            }
            state_t out = parent;
            out.clip = {
                {std::max(out.clip.min.x, low.x),  std::max(out.clip.min.y, low.y) },
                {std::min(out.clip.max.x, high.x), std::min(out.clip.max.y, high.y)}
            };
            return out;
        }

        // moved along its stack
        state_t moved(const shown_t& s, u32 index, const state_t& parent, f32 way)
        {
            const vec2 axis = s.items[index].stack == stack_e::ROW ? parent.axis_x : parent.axis_y;
            state_t out = parent;
            out.offset = parent.offset + axis * std::round(way);
            return out;
        }

        state_t state_of(const shown_t& s, const own_state_t& own)
        {
            const state_t& parent = s.list.states[own.parent];
            const scroll_t* scroll = s.nodes[own.node].scroll != NONE ? &s.scrolls[s.nodes[own.node].scroll] : nullptr;
            switch (own.kind)
            {
            case state_kind_e::EFFECT: return effect_of(s, own.node, parent);
            case state_kind_e::CLIP: return clip_of(s, own.node, parent);
            case state_kind_e::SCROLL: return moved(s, own.node, parent, -scroll->at);
            case state_kind_e::BAR:
                return moved(s, own.node, parent,
                             scroll->most > 0.0f ? scroll->at / scroll->most * scroll->bar_way : 0.0f);
            case state_kind_e::OPEN: break;
            }
            state_t out = parent;
            out.clip = s.view.clip;
            return out;
        }

        struct drawer_t
        {
            shown_t& s;
            u32 state = 0;
            // the pointer goes through what is before it
            u32 open_until = 0;

            u32 add(u32 node, state_kind_e kind)
            {
                const own_state_t own = {.node = node, .parent = state, .kind = kind};
                s.states.push_back(own);
                return s.list.add_state(state_of(s, own));
            }

            // over its contents, in the padding of its far side
            void bar(u32 index)
            {
                const node_t& node = s.nodes[index];
                const layout_item_t& it = s.items[index];
                scroll_t& scroll = s.scrolls[node.scroll];
                const box_style_t& b = node.style.box;
                if (scroll.most <= 0.0f || b.bar_color.w <= 0.0f || b.bar_width <= 0.0f) { return; }
                const u32 a = it.stack == stack_e::ROW ? 0 : 1;
                const u32 across = 1 - a;
                const rect_t box = whole_pixels(it);
                const rect_t in = inside_of(it);
                const f32 width = line_width(b.bar_width, s.scale);
                const f32 room = in.max[a] - in.min[a];
                const f32 length = std::min(std::max(room * room / (room + scroll.most), 3.0f * width), room);
                scroll.bar_way = room - length;

                rect_t thumb;
                thumb.min[a] = in.min[a];
                thumb.max[a] = in.min[a] + length;
                const f32 side = std::round(std::max((it.pad_high[across] - width) * 0.5f, 0.0f));
                thumb.max[across] = box.max[across] - side;
                thumb.min[across] = thumb.max[across] - width;
                const u32 own = add(index, state_kind_e::BAR);
                const f32 r = width * 0.5f;
                s.list.box({
                    .rect = thumb, .color = color_t::from(b.bar_color), .radii = {r, r, r, r}
                });
                if (scroll.solid) { s.solids.push_back({.rect = thumb, .state = own, .node = index, .bar = true}); }
            }

            // out of the states that ended before it
            void leave(u32 index, u32 base)
            {
                while (state != base && index >= s.nodes[s.states[state - 1].node].end)
                {
                    const own_state_t own = s.states[state - 1];
                    state = own.parent;
                    if (own.kind == state_kind_e::CLIP && s.nodes[own.node].scroll != NONE) { bar(own.node); }
                }
            }

            // more than its room before or after what is seen: a long list costs what is seen of it
            bool far_off(u32 index)
            {
                const u32 parent = s.nodes[index].parent;
                if (parent == NONE || s.nodes[parent].scroll == NONE) { return false; }
                const scroll_t& scroll = s.scrolls[s.nodes[parent].scroll];
                const u32 a = s.items[parent].stack == stack_e::ROW ? 0 : 1;
                const f32 at = s.items[index].at[a] - inside_of(s.items[parent]).min[a];
                return at + s.items[index].extent[a] < scroll.drawn_from || at > scroll.drawn_to;
            }

            // the focus still finds them
            void skip(u32 index)
            {
                const u32 end = s.nodes[index].end;
                for (auto c = std::ranges::lower_bound(s.controls, index, {}, &control_t::node);
                     c != s.controls.end() && c->node < end; ++c)
                {
                    c->state = state;
                }
            }

            void draw(u32 first, u32 end, u32 list)
            {
                const u32 base = state;
                for (u32 i = first; i < end;)
                {
                    const layout_item_t& it = s.items[i];
                    const node_t& node = s.nodes[i];
                    // an open list comes last
                    if (it.hidden || (node.content.control == control_e::LIST && i != list))
                    {
                        i = it.end;
                        continue;
                    }
                    leave(i, base);
                    if (far_off(i))
                    {
                        skip(i);
                        i = it.end;
                        continue;
                    }
                    if (node.style.effect.set.any()) { state = add(i, state_kind_e::EFFECT); }
                    s.list.set_state(state);
                    const rect_t rect = whole_pixels(it);
                    draw_box(s, node, rect);

                    const bool own_control = node.control != NONE && s.controls[node.control].node == i;
                    if (own_control) { s.controls[node.control].state = state; }
                    if (!node.content.pointer) { open_until = std::max(open_until, node.end); }
                    const box_style_t& b = node.style.box;
                    const bool seen =
                        b.color.w > 0.0f || node.content.image || (b.border > 0.0f && b.border_color.w > 0.0f);
                    if (i >= open_until && (own_control || seen || node.scroll != NONE))
                    {
                        s.solids.push_back({.rect = rect, .state = state, .node = i});
                    }

                    if (node.style.layout.clip || node.scroll != NONE) { state = add(i, state_kind_e::CLIP); }
                    if (node.scroll != NONE)
                    {
                        scroll_t& scroll = s.scrolls[node.scroll];
                        const f32 room = room_of(s, scroll);
                        scroll.solid = i >= open_until;
                        scroll.drawn_from = scroll.at - room;
                        scroll.drawn_to = scroll.at + 2.0f * room;
                        state = add(i, state_kind_e::SCROLL);
                    }
                    if (!node.content.text.empty()) { draw_text(s, node, it, rect); }
                    i++;
                }
                leave(end, base);
            }
        };

        void make_quads(shown_t& s)
        {
            ZoneScopedN("UI quads");
            s.list.clear();
            s.list.states[0] = s.view;
            s.states.clear();
            s.solids.clear();
            drawer_t d{.s = s};
            d.draw(0, static_cast<u32>(s.nodes.size()), NONE);
            const u32 list = open_list(s);
            if (list == NONE || s.items[list].hidden) { return; }
            const control_t* choice = control_by(s, s.open);
            d.state = choice->state;
            d.open_until = 0;
            d.state = d.add(list, state_kind_e::OPEN);
            d.draw(list, s.nodes[list].end, list);
        }

        void make_states(shown_t& s)
        {
            s.list.states[0] = s.view;
            for (size_t i = 0; i < s.states.size(); i++) { s.list.states[i + 1] = state_of(s, s.states[i]); }
        }

        // --- a frame

        bool pending(asset_handle_t asset)
        {
            const asset_state_e state = assets::state(asset);
            return state == asset_state_e::QUEUED || state == asset_state_e::LOADING;
        }

        void need(shown_t& s, asset_handle_t asset)
        {
            if (!asset || holds(s.assets, asset)) { return; }
            s.assets.push_back(asset);
            s.waiting = s.waiting || pending(asset);
        }

        // what was no longer needed goes with the next build
        void gather_assets(shown_t& s)
        {
            for (u32 i = s.inherit_first; i < s.inherit_end; i++)
            {
                const node_t& node = s.nodes[i];
                need(s, node.content.image);
                need(s, node.style.text.font ? node.style.text.font : g_default_font);
            }
        }

        bool data_changed(const shown_t& s)
        {
            return std::ranges::any_of(s.documents,
                                       [](const data_dep_t& d)
                                       {
                                           const data_asset_t* asset = assets::get(asset_t<data_asset_t>{d.asset});
                                           return (asset ? asset->version : 0) != d.version;
                                       });
        }

        void texts_changed(shown_t& s)
        {
            for (node_t& node : s.nodes) { node.text_changed = true; }
            s.dirty |= LAYOUT;
        }

        // --- the world's screens

        // beside an entity's ui_screen_t while it is shown
        struct screen_instance_t
        { instance_t instance; };

        void on_screen_gone(ecs::registry_t& reg, ecs::entity_t entity)
        { close(reg.get<screen_instance_t>(entity).instance); }

        // connected once per world
        struct connected_t
        {
        };

        void connect(ecs::registry_t& reg)
        {
            if (reg.ctx().contains<connected_t>()) { return; }
            reg.ctx().emplace<connected_t>();
            reg.on_destroy<screen_instance_t>().connect<&on_screen_gone>();
        }

        instance_t show(ecs::registry_t& reg, ecs::entity_t entity, const ui_screen_t& screen)
        {
            screen_instance_t* own = reg.try_get<screen_instance_t>(entity);
            if (!own || !find(own->instance))
            {
                const instance_t opened = open(screen.document, screen.layer);
                own = &reg.emplace_or_replace<screen_instance_t>(entity, opened);
            }
            shown_t& s = *find(own->instance);
            if (!(s.document == screen.document))
            {
                s.document = screen.document;
                s.dirty |= BUILD;
                s.warned.clear();
            }
            s.layer = screen.layer;
            s.visible = screen.visible;
            return own->instance;
        }

        void update_screens(ecs::registry_t& reg)
        {
            connect(reg);
            // removed, or off
            for (const ecs::entity_t entity : reg.view<screen_instance_t>())
            {
                if (!reg.all_of<ui_screen_t>(entity)) { reg.remove<screen_instance_t>(entity); }
            }
            for (auto [entity, screen] : reg.view<ui_screen_t>().each()) { show(reg, entity, screen); }
        }
    } // namespace

    instance_t open(data_ref_t<ui_document_t> document, i32 layer)
    {
        need_font();
        auto s = std::make_unique<shown_t>();
        s->id = g_next_id++;
        s->document = document;
        s->layer = layer;
        g_shown.push_back(std::move(s));
        return {g_shown.back()->id};
    }

    instance_t open(std::string_view path, i32 layer)
    { return open(data_ref_t<ui_document_t>{assets::load<data_asset_t>(path)}, layer); }

    void close(instance_t instance)
    {
        std::erase_if(g_shown, [instance](const std::unique_ptr<shown_t>& s) { return s->id == instance.id; });
    }

    instance_t instance_of(entity_ref_t entity)
    {
        if (!entity.valid() || !entity.world->simulating()) { return {}; }
        const ui_screen_t* screen = entity.world->registry.try_get<ui_screen_t>(entity.id);
        if (!screen) { return {}; }
        connect(entity.world->registry);
        return show(entity.world->registry, entity.id, *screen);
    }

    void set_visible(instance_t instance, bool visible)
    {
        if (shown_t* s = find(instance)) { s->visible = visible; }
    }

    namespace detail
    {
        rect_t whole_pixels(const layout_item_t& it)
        {
            return {
                {std::round(it.at.x),               std::round(it.at.y)              },
                {std::round(it.at.x + it.extent.x), std::round(it.at.y + it.extent.y)}
            };
        }

        rect_t inside_of(const layout_item_t& it)
        {
            const rect_t rect = whole_pixels(it);
            return {
                {rect.min.x + it.pad_low.x,  rect.min.y + it.pad_low.y },
                {rect.max.x - it.pad_high.x, rect.max.y - it.pad_high.y}
            };
        }

        vec2 through(const state_t& s, vec2 p)
        { return {s.axis_x.x * p.x + s.axis_y.x * p.y + s.offset.x, s.axis_x.y * p.x + s.axis_y.y * p.y + s.offset.y}; }

        bool back_through(const state_t& s, vec2 p, vec2& out)
        {
            const f32 det = s.axis_x.x * s.axis_y.y - s.axis_y.x * s.axis_x.y;
            if (std::abs(det) < 1e-6f) { return false; }
            const vec2 d = p - s.offset;
            out = {(d.x * s.axis_y.y - d.y * s.axis_y.x) / det, (d.y * s.axis_x.x - d.x * s.axis_x.y) / det};
            return true;
        }

        void refresh(shown_t& s, vec2 extent, f32 scale)
        {
            need_font();
            if ((s.dirty & BUILD) != 0 || data_changed(s))
            {
                ZoneScopedN("UI build");
                build(s);
                s.assets.clear();
                s.waiting = false;
                s.dirty = LAYOUT | INHERIT;
                s.inherit_first = 0;
                s.inherit_end = static_cast<u32>(s.nodes.size());
            }
            if (s.recheck) { check_controls(s); }
            if ((s.dirty & INHERIT) != 0)
            {
                inherit(s);
                gather_assets(s);
                s.inherit_first = NONE;
                s.inherit_end = 0;
            }

            if (s.waiting)
            {
                s.waiting = std::ranges::any_of(s.assets, &pending);
                if (!s.waiting) { texts_changed(s); }
            }
            const std::span<const asset_handle_t> reloaded = assets::reloaded_this_frame();
            if (!reloaded.empty() && std::ranges::find_first_of(s.assets, reloaded) != s.assets.end())
            {
                texts_changed(s);
            }
            const f32 whole = std::min(extent.x / s.reference.x, extent.y / s.reference.y) * scale;
            if (extent.x != s.extent.x || extent.y != s.extent.y || whole != s.scale)
            {
                s.extent = extent;
                s.scale = whole;
                texts_changed(s);
            }
            s.ready = s.ready || (!s.waiting && !s.nodes.empty());
            if (!s.ready) { return; }

            if ((s.dirty & LAYOUT) != 0) { lay_out(s); }
            if (s.reveal != 0) { reveal(s); }
            if ((s.dirty & (LAYOUT | QUADS)) != 0) { make_quads(s); }
            else if ((s.dirty & STATES) != 0) { make_states(s); }
            s.dirty = CLEAN;
        }

        void set_view(shown_t& s, const state_t& view)
        {
            if (std::memcmp(&s.view, &view, sizeof(state_t)) == 0) { return; }
            s.view = view;
            s.dirty |= STATES;
        }

        void scrolled(shown_t& s, const scroll_t& scroll)
        {
            const bool drawn = scroll.at >= scroll.drawn_from && scroll.at + room_of(s, scroll) <= scroll.drawn_to;
            s.dirty |= drawn ? STATES : QUADS;
        }

        void value_changed(shown_t& s, node_t& node)
        {
            s.recheck = true;
            s.dirty |= QUADS;
            if (node.content.control == control_e::CHOICE)
            {
                choose_text(node.content);
                node.text_changed = true;
                s.dirty |= LAYOUT;
            }
            const u32 first = static_cast<u32>(&node - s.nodes.data()) + 1;
            if (node.content.control != control_e::SLIDER) { return; }
            for (u32 i = first; i < node.end; i = s.nodes[i].end)
            {
                if (s.nodes[i].content.control == control_e::HANDLE) { s.dirty |= LAYOUT; }
            }
        }

        void restyle(shown_t& s, u32 index)
        {
            node_t& node = s.nodes[index];
            if (node.source_count == 0) { return; }
            const std::span<const source_t> sources(&s.sources[node.first_source], node.source_count);
            const u8 states = s.controls[node.control].states;
            style_t made;
            for (const source_t& from : sources)
            {
                if (from.states == 0) { merge(made, *from.values); }
            }
            for (const u8 state : {ON, FOCUSED, PRESSED, DISABLED})
            {
                if ((states & state) == 0) { continue; }
                for (const source_t& from : sources)
                {
                    if (from.states == state) { merge(made, *from.values); }
                }
            }
            // code has the last word
            const auto change = std::ranges::find(s.changes, node.path, &change_t::path);
            if (node.path != 0 && change != s.changes.end()) { merge(made, change->own); }

            if (!same(node.style.layout, made.layout)) { s.dirty |= LAYOUT; }
            if (!same(node.style.box, made.box)) { s.dirty |= QUADS; }
            if (!same(node.own_text, made.text)) { inherit_from(s, index); }
            if (!same(node.style.effect, made.effect))
            {
                // its first effect gives the element a state of its own
                s.dirty |= node.style.effect.set.any() && made.effect.set.any() ? STATES : QUADS;
            }
            node.style.layout = made.layout;
            node.style.box = made.box;
            node.style.effect = made.effect;
            node.own_text = made.text;
        }
    } // namespace detail

    void set_scale(f32 scale) { g_scale = std::clamp(scale, 0.1f, 10.0f); }
    f32 scale() { return g_scale; }

    namespace
    {
        // a content value: kept as a change, given to the element; made says what has to be made again
        template <typename T>
        void set_content(instance_t instance, const name_t& element, u32 field, T content_t::* member,
                         const auto& value, auto&& made)
        {
            shown_t* s = find(instance);
            if (!s) { return; }
            change_t& c = change_of(*s, element.hash);
            if (c.content.set.has(field) && c.content.*member == value) { return; }
            c.content.*member = value;
            c.content.set.add(field);

            node_t* node = node_of(*s, element);
            if (!node || node->content.*member == value) { return; }
            node->content.*member = value;
            made(*s, *node);
        }
    } // namespace

    void set_text(instance_t instance, const name_t& element, std::string_view text)
    {
        set_content(instance, element, content_fields().text, &content_t::text, text,
                    [](shown_t& s, node_t& node)
                    {
                        node.text_changed = true;
                        s.dirty |= LAYOUT;
                    });
    }

    void set_image(instance_t instance, const name_t& element, asset_t<texture_t> image)
    {
        set_content(instance, element, content_fields().image, &content_t::image, image,
                    [](shown_t& s, node_t& node)
                    {
                        need(s, node.content.image);
                        s.dirty |= LAYOUT;
                    });
    }

    void set_value(instance_t instance, const name_t& element, f32 value)
    {
        set_content(instance, element, content_fields().value, &content_t::value, value,
                    [](shown_t& s, node_t& node) { value_changed(s, node); });
    }

    void set_visible(instance_t instance, const name_t& element, bool visible)
    {
        set_content(instance, element, content_fields().visible, &content_t::visible, visible,
                    [](shown_t& s, node_t&) { s.dirty |= LAYOUT; });
    }

    void set_enabled(instance_t instance, const name_t& element, bool enabled)
    {
        set_content(instance, element, content_fields().enabled, &content_t::enabled, enabled,
                    [](shown_t& s, node_t&) { s.recheck = true; });
    }

    namespace
    {
        template <typename T>
        void set_item_texts(instance_t instance, const name_t& element, std::span<const T> items)
        {
            shown_t* s = find(instance);
            if (!s) { return; }
            content_t& content = change_of(*s, element.hash).content;
            const u32 field = content_fields().items;
            if (content.set.has(field) && std::ranges::equal(content.items, items)) { return; }
            content.items.assign(items.begin(), items.end());
            content.set.add(field);
            node_of(*s, element);
            s->dirty |= BUILD;
        }
    } // namespace

    void set_items(instance_t instance, const name_t& element, std::span<const std::string_view> items)
    { set_item_texts(instance, element, items); }

    void set_items(instance_t instance, const name_t& element, std::span<const std::string> items)
    { set_item_texts(instance, element, items); }

    void set_style(instance_t instance, const name_t& element, data_ref_t<ui_style_t> style)
    {
        shown_t* s = find(instance);
        if (!s) { return; }
        change_t& c = change_of(*s, element.hash);
        if (c.style == style) { return; }
        c.style = style;
        node_of(*s, element);
        s->dirty |= BUILD;
    }

    void reset(instance_t instance, const name_t& element)
    {
        shown_t* s = find(instance);
        if (s && std::erase_if(s->changes, [&](const change_t& c) { return c.path == element.hash; }) > 0)
        {
            s->dirty |= BUILD;
        }
    }

    namespace detail
    {
        namespace
        {
            // false: it was that already
            template <typename G>
            bool set_in(G& group, u32 offset, const void* value)
            {
                const std::vector<field_span_t>& fields = fields_of<G>();
                const auto f = std::ranges::find(fields, offset, &field_span_t::offset);
                const u32 index = static_cast<u32>(f - fields.begin());
                u8* at = reinterpret_cast<u8*>(&group) + offset;
                if (group.set.has(index) && std::memcmp(at, value, f->size) == 0) { return false; }
                std::memcpy(at, value, f->size);
                group.set.add(index);
                return true;
            }
        } // namespace

        void set_value_of(instance_t instance, const name_t& element, group_e group, u32 offset, const void* value)
        {
            shown_t* s = find(instance);
            if (!s) { return; }
            style_t& own = change_of(*s, element.hash).own;
            node_t* node = node_of(*s, element);
            const auto apply = [&](auto style_t::* member, u8 made)
            {
                if (!set_in(own.*member, offset, value) || !node) { return; }
                set_in(node->style.*member, offset, value);
                s->dirty |= made;
            };
            switch (group)
            {
            case group_e::LAYOUT: apply(&style_t::layout, LAYOUT); break;
            case group_e::BOX: apply(&style_t::box, QUADS); break;
            case group_e::TEXT:
                if (set_in(own.text, offset, value) && node)
                {
                    set_in(node->own_text, offset, value);
                    inherit_from(*s, static_cast<u32>(node - s->nodes.data()));
                }
                break;
            case group_e::EFFECT:
            {
                // its first effect gives the element a state of its own
                const bool had = node && node->style.effect.set.any();
                apply(&style_t::effect, had ? STATES : QUADS);
                break;
            }
            }
        }

        void end_play() { g_shown.clear(); }

        void shutdown()
        {
            g_shown.clear();
            g_default_font = {};
        }

        void update(world_t& world)
        {
            ZoneScopedN("UI documents");
            if (!world.simulating()) { return; }
            update_screens(world.registry);
            if (g_shown.empty()) { return; }

            const VkExtent2D output = renderer::frame::next_extent();
            if (output.width == 0 || output.height == 0) { return; }
            const vec2 extent = {static_cast<f32>(output.width), static_cast<f32>(output.height)};
            for (const std::unique_ptr<shown_t>& s : g_shown)
            {
                if (!s->visible)
                {
                    let_go(*s);
                    continue;
                }
                refresh(*s, extent, g_scale);
                if (s->ready) { draw(s->list, s->layer); }
            }
        }
    } // namespace detail

    rect_t rect_of(instance_t instance, const name_t& element)
    {
        shown_t* s = find(instance);
        const node_t* node = s ? node_of(*s, element) : nullptr;
        if (!node) { return {}; }
        const size_t index = static_cast<size_t>(node - s->nodes.data());
        return index < s->items.size() && !s->items[index].hidden ? whole_pixels(s->items[index]) : rect_t{};
    }
} // namespace tau::ui
