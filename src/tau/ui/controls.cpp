#include "tau/audio/audio.h"
#include "tau/audio/audio_internal.h"
#include "tau/input.h"
#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/render/frame.h"
#include "tau/ui/document.h"
#include "tau/ui/instance.h"
#include "tau/ui/ui_internal.h"
#include "tau/world.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>

namespace tau::ui
{
    using namespace detail;

    namespace
    {
        using input::key_e;
        using input::pad_axis_e;
        using input::pad_button_e;

        input::action_t add_button(const char* name, std::initializer_list<input::binding_t> bindings)
        {
            input::action_desc_t desc = {.name = name, .set = input::UI_ACTIONS};
            std::ranges::copy(bindings, desc.bindings);
            return input::add_action(desc);
        }

        const input::action_t g_confirm = add_button("ui_confirm", {key_e::ENTER, key_e::SPACE, pad_button_e::SOUTH});
        const input::action_t g_back = add_button("ui_back", {key_e::ESCAPE, key_e::BACKSPACE, pad_button_e::EAST});

        struct way_t
        {
            input::action_t action;
            // 0 along x
            u32 axis = 0;
            f32 sign = 1.0f;
        };

        way_t add_way(const char* name, u32 axis, f32 sign, std::initializer_list<input::binding_t> bindings)
        { return {add_button(name, bindings), axis, sign}; }

        // the stick's y is + up
        const way_t g_ways[] = {
            add_way("ui_left", 0, -1.0f,
                    {key_e::LEFT,  key_e::A, pad_button_e::DPAD_LEFT,  {pad_axis_e::LEFT_X, {-1, 0}}}
                      ),
            add_way("ui_right", 0, 1.0f,
                    {key_e::RIGHT, key_e::D, pad_button_e::DPAD_RIGHT, {pad_axis_e::LEFT_X, {1, 0}} }
                      ),
            add_way("ui_up", 1, -1.0f, {key_e::UP,    key_e::W, pad_button_e::DPAD_UP,    {pad_axis_e::LEFT_Y, {1, 0}} }
                      ),
            add_way("ui_down", 1, 1.0f,
                    {key_e::DOWN,  key_e::S, pad_button_e::DPAD_DOWN,  {pad_axis_e::LEFT_Y, {-1, 0}}}
                      ),
        };

        constexpr f32 REPEAT_FIRST = 0.4f;
        constexpr f32 REPEAT_NEXT = 0.09f;
        // of a slider without steps, for one press
        constexpr f32 SLIDER_PART = 0.05f;
        // of the reference size, for a notch
        constexpr f32 WHEEL = 120.0f;
        // how fast it nears its target, per second
        constexpr f32 SCROLL_RATE = 20.0f;
        // pixels until the pointer counts as used: a knocked desk does not take the focus from the pad
        constexpr f32 POINTER_USED = 4.0f;
        // and it forgets, pixels per second
        constexpr f32 POINTER_STILL = 8.0f;

        struct player_t
        {
            // the pointer has the focus, not the keys or the pad
            bool pointer = true;
            f32 pointer_way = 0.0f;
            // the document that has the input, by shown_t::id
            u32 modal = 0;
            bool over = false;

            // the button is down on it, by shown_t::id: a control, a scroll bar (scroll_t's key) or neither
            u32 holding = 0;
            u32 held_control = 0;
            u32 held_bar = 0;
            // from the handle's or the bar's place to the pointer
            f32 grab = 0.0f;

            i32 way = -1;
            f32 repeat_in = 0.0f;
        };

        player_t g_player;

        struct hit_t
        {
            shown_t* shown = nullptr;
            u32 node = NONE;
            bool bar = false;
            vec2 at;
            explicit operator bool() const { return shown != nullptr; }
        };

        bool within(const rect_t& r, vec2 p)
        { return p.x >= r.min.x && p.y >= r.min.y && p.x < r.max.x && p.y < r.max.y; }

        control_t* own_control(shown_t& s, u32 node)
        {
            const u32 index = node != NONE ? s.nodes[node].control : NONE;
            return index != NONE ? &s.controls[index] : nullptr;
        }

        hit_t hit_in(shown_t& s, vec2 p)
        {
            for (size_t i = s.solids.size(); i-- > 0;)
            {
                const solid_t& solid = s.solids[i];
                const state_t& state = s.list.states[solid.state];
                vec2 at;
                if (state.opacity <= 0.0f || !within(state.clip, p) || !back_through(state, p, at)) { continue; }
                if (within(solid.rect, at)) { return {&s, solid.node, solid.bar, at}; }
            }
            return {};
        }

        bool below(const shown_t& s, u32 node, u32 top) { return node >= top && node < s.nodes[top].end; }

        bool leaves(const shown_t& s, u32 node)
        {
            return std::ranges::any_of(s.leaving, [&](const leaving_t& l) { return below(s, node, l.node); });
        }

        bool usable(const shown_t& s, const control_t& c)
        { return !c.disabled && !s.items[c.node].hidden && !leaves(s, c.node); }

        void hear(const shown_t& s, u32 key, asset_t<sound_t> sound_style_t::* which)
        {
            const control_t* c = control_by(s, key);
            if (!c || c->disabled) { return; }
            if (const asset_t<sound_t> sound = s.nodes[c->node].style.sound.*which)
            {
                audio::play(sound, {.bus = audio::detail::ui_bus()});
            }
        }

        event_t& event_of(shown_t& s, u32 node)
        {
            const node_t& n = s.nodes[node];
            for (event_t& e : s.events)
            {
                if (e.path == n.path) { return e; }
            }
            const u32 list = n.item != NONE ? s.nodes[n.parent].path : 0;
            return s.events.emplace_back(event_t{.path = n.path, .list = list, .item = n.item});
        }

        void set_by_player(shown_t& s, u32 node, f32 value)
        {
            node_t& n = s.nodes[node];
            if (n.content.value == value) { return; }
            n.content.value = value;
            if (n.path != 0)
            {
                content_t& kept = change_of(s, n.path).content;
                kept.value = value;
                kept.set.add(value_field());
            }
            event_of(s, node).changed = true;
            value_changed(s, n);
        }

        // 0 .. 1 along a slider, on its steps
        void slide(shown_t& s, u32 node, f32 part)
        {
            const content_t& c = s.nodes[node].content;
            const f32 way = c.range.y - c.range.x;
            f32 value = c.range.x + std::clamp(part, 0.0f, 1.0f) * way;
            if (c.step > 0.0f) { value = c.range.x + std::round((value - c.range.x) / c.step) * c.step; }
            const f32 before = part_of(c);
            const f32 last = c.value;
            set_by_player(s, node, std::clamp(value, std::min(c.range.x, c.range.y), std::max(c.range.x, c.range.y)));
            const f32 now = part_of(c);
            const bool passed =
                c.step > 0.0f ? c.value != last : std::floor(before / SLIDER_PART) != std::floor(now / SLIDER_PART);
            if (passed) { hear(s, key_of(s.nodes[node], node), &sound_style_t::change); }
        }

        u32 handle_of(const shown_t& s, u32 slider)
        {
            for (u32 i = slider + 1; i < s.nodes[slider].end; i = s.nodes[i].end)
            {
                if (s.nodes[i].content.control == control_e::HANDLE && !s.items[i].hidden) { return i; }
            }
            return NONE;
        }

        // at: the pointer in the slider's pixels
        void drag_slider(shown_t& s, u32 node, f32 at)
        {
            const u32 handle = handle_of(s, node);
            if (handle != NONE)
            {
                const rect_t in = inside_of(s.items[node]);
                const f32 width = s.items[handle].extent.x;
                const f32 way = in.max.x - in.min.x - width;
                if (way > 0.0f) { slide(s, node, (at - g_player.grab - in.min.x - width * 0.5f) / way); }
                return;
            }
            const rect_t box = whole_pixels(s.items[node]);
            if (box.max.x > box.min.x) { slide(s, node, (at - box.min.x) / (box.max.x - box.min.x)); }
        }

        void focus_on(shown_t& s, u32 key, bool seen)
        {
            if (s.focus == key && s.focus_seen == seen) { return; }
            s.focus = key;
            s.focus_seen = seen;
            s.recheck = true;
        }

        // by the player: heard, where it was not yet
        void go_on(shown_t& s, u32 key)
        {
            if (s.focus != key || !s.focus_seen) { hear(s, key, &sound_style_t::focus); }
            focus_on(s, key, true);
        }

        u32 list_of(const shown_t& s, u32 choice)
        {
            for (u32 i = choice + 1; i < s.nodes[choice].end; i = s.nodes[i].end)
            {
                if (s.nodes[i].content.control == control_e::LIST) { return i; }
            }
            return NONE;
        }

        void open_choice(shown_t& s, const control_t& choice, u32 list)
        {
            s.open = choice.key;
            s.recheck = true;
            come_in(s, list);
            const u32 picked = static_cast<u32>(std::max(s.nodes[choice.node].content.value + 0.5f, 0.0f));
            for (const control_t& c : s.controls)
            {
                const node_t& n = s.nodes[c.node];
                if (n.parent != list || n.item != picked) { continue; }
                s.reveal = c.key;
                s.reveal_now = true;
                if (!g_player.pointer) { focus_on(s, c.key, true); }
            }
        }

        void shut(shown_t& s)
        {
            const u32 list = open_list(s);
            s.open = 0;
            s.recheck = true;
            if (list != NONE) { go_out(s, list); }
        }

        void close_choice(shown_t& s)
        {
            if (s.open == 0) { return; }
            if (!g_player.pointer) { focus_on(s, s.open, true); }
            shut(s);
        }

        void next_item(shown_t& s, u32 node, i32 by, bool around)
        {
            const content_t& c = s.nodes[node].content;
            const i32 count = static_cast<i32>(c.items.size());
            if (count == 0) { return; }
            i32 next = static_cast<i32>(c.value + 0.5f) + by;
            next = around ? (next + count) % count : std::clamp(next, 0, count - 1);
            set_by_player(s, node, static_cast<f32>(next));
        }

        // a click or confirm
        void use(shown_t& s, control_t c)
        {
            const u32 parent = s.nodes[c.node].parent;
            event_of(s, c.node).clicked = true;
            hear(s, c.key, &sound_style_t::click);
            // an item of an open list
            if (parent != NONE && s.nodes[parent].content.control == control_e::LIST)
            {
                const f32 item = static_cast<f32>(s.nodes[c.node].item);
                set_by_player(s, s.nodes[parent].parent, item);
                close_choice(s);
                return;
            }
            const content_t& content = s.nodes[c.node].content;
            switch (content.control)
            {
            case control_e::TOGGLE:
                set_by_player(s, c.node, part_of(content) >= 0.5f ? content.range.x : content.range.y);
                break;
            case control_e::CHOICE:
                if (const u32 list = list_of(s, c.node); list == NONE) { next_item(s, c.node, 1, true); }
                else if (s.open == c.key) { close_choice(s); }
                else
                {
                    open_choice(s, c, list);
                }
                break;
            default: break;
            }
        }

        // --- the pointer

        void hold(shown_t& s, const hit_t& hit, vec2 pointer)
        {
            g_player.holding = s.id;
            g_player.held_control = 0;
            g_player.held_bar = 0;
            g_player.grab = 0.0f;
            if (hit.bar)
            {
                g_player.held_bar = s.scrolls[s.nodes[hit.node].scroll].key;
                g_player.grab = hit.at[s.items[hit.node].stack == stack_e::ROW ? 0 : 1];
                return;
            }
            const control_t* c = own_control(s, hit.node);
            if (!c || c->disabled) { return; }
            g_player.held_control = c->key;
            s.pressed = c->key;
            s.recheck = true;

            // a handle is held where it was taken, a press beside it brings it there
            const u32 handle = s.nodes[c->node].content.control == control_e::SLIDER ? handle_of(s, c->node) : NONE;
            vec2 at;
            if (handle == NONE || !back_through(s.list.states[c->state], pointer, at)) { return; }
            const rect_t rect = whole_pixels(s.items[handle]);
            if (at.x >= rect.min.x && at.x < rect.max.x) { g_player.grab = at.x - (rect.min.x + rect.max.x) * 0.5f; }
        }

        // what is held follows the pointer
        void drag(shown_t& s, vec2 pointer)
        {
            vec2 at;
            if (g_player.held_bar != 0)
            {
                const auto scroll = std::ranges::find(s.scrolls, g_player.held_bar, &scroll_t::key);
                const auto bar =
                    std::ranges::find_if(s.solids, [&](const solid_t& b)
                                         { return b.bar && s.nodes[b.node].scroll == scroll - s.scrolls.begin(); });
                if (scroll == s.scrolls.end() || bar == s.solids.end() || scroll->bar_way <= 0.0f) { return; }
                const u32 around = s.states[bar->state - 1].parent;
                if (!back_through(s.list.states[around], pointer, at)) { return; }
                const f32 along = at[s.items[scroll->node].stack == stack_e::ROW ? 0 : 1];
                scroll->target =
                    std::clamp((along - g_player.grab) / scroll->bar_way * scroll->most, 0.0f, scroll->most);
                if (scroll->at != scroll->target)
                {
                    scroll->at = scroll->target;
                    scrolled(s, *scroll);
                }
                return;
            }
            const control_t* c = control_by(s, g_player.held_control);
            if (!c || c->disabled || s.nodes[c->node].content.control != control_e::SLIDER) { return; }
            if (back_through(s.list.states[c->state], pointer, at)) { drag_slider(s, c->node, at.x); }
        }

        void turn_wheel(const hit_t& hit, f32 notches)
        {
            shown_t& s = *hit.shown;
            for (u32 node = hit.node; node != NONE; node = s.nodes[node].parent)
            {
                if (s.nodes[node].scroll == NONE) { continue; }
                scroll_t& scroll = s.scrolls[s.nodes[node].scroll];
                const f32 target = std::clamp(scroll.target - notches * WHEEL * s.scale, 0.0f, scroll.most);
                // at its end the one around it moves
                if (target == scroll.target) { continue; }
                scroll.target = target;
                return;
            }
        }

        // a marker is none
        bool is_modal(const shown_t& s) { return s.modal && !s.placed; }

        // the topmost document's that stops it; a modal one ends it
        hit_t hit_at(vec2 pointer)
        {
            static std::vector<shown_t*> order;
            order.clear();
            for (const auto& s : all_shown())
            {
                if (in_use(*s)) { order.push_back(s.get()); }
            }
            // in place: a stable_sort allocates
            for (size_t i = 1; i < order.size(); i++)
            {
                for (size_t k = i; k > 0 && order[k - 1]->layer > order[k]->layer; k--)
                {
                    std::swap(order[k - 1], order[k]);
                }
            }
            for (size_t i = order.size(); i-- > 0;)
            {
                const hit_t hit = hit_in(*order[i], pointer);
                if (hit || is_modal(*order[i])) { return hit; }
            }
            return {};
        }

        void take_pointer(vec2 pointer, bool free)
        {
            const hit_t hit = free ? hit_at(pointer) : hit_t{};
            g_player.over = bool(hit);
            // beside an open list only its choice is there
            bool beside = false;
            if (hit)
            {
                const u32 list = open_list(*hit.shown);
                beside = list != NONE && !below(*hit.shown, hit.node, list) &&
                         !below(*hit.shown, hit.node, hit.shown->nodes[list].parent);
            }

            const bool pressed = free && input::mouse_pressed(input::mouse_button_e::LEFT);
            if (g_player.over)
            {
                input::detail::take_buttons();
                if (const f32 notches = input::scroll_delta(); notches != 0.0f)
                {
                    if (!beside) { turn_wheel(hit, notches); }
                    input::detail::take_scroll();
                }
            }
            if (pressed)
            {
                g_player.pointer = true;
                for (const auto& s : all_shown())
                {
                    if (s->open != 0 && (s.get() != hit.shown || beside)) { close_choice(*s); }
                }
                if (hit && !beside) { hold(*hit.shown, hit, pointer); }
            }

            shown_t* held = find({g_player.holding});
            // closed under the pointer
            if (!held) { g_player.holding = 0; }
            if (held && free) { drag(*held, pointer); }
            if (held && (input::mouse_released(input::mouse_button_e::LEFT) || !free))
            {
                const u32 key = g_player.held_control;
                g_player.holding = 0;
                held->pressed = 0;
                held->recheck = true;
                const control_t* c = hit.shown == held && !hit.bar ? own_control(*held, hit.node) : nullptr;
                if (free && c && c->key == key && !c->disabled) { use(*held, *c); }
                held = nullptr;
            }

            if (!g_player.pointer) { return; }
            for (const auto& s : all_shown())
            {
                if (s.get() == held && g_player.held_control != 0)
                {
                    focus_on(*s, g_player.held_control, true);
                    continue;
                }
                const control_t* c =
                    hit.shown == s.get() && !beside && !hit.bar && !held ? own_control(*s, hit.node) : nullptr;
                if (c && !c->disabled)
                {
                    // what came under a resting pointer is not heard
                    const vec2 moved = input::mouse_delta();
                    if (moved.x != 0.0f || moved.y != 0.0f) { go_on(*s, c->key); }
                    else
                    {
                        focus_on(*s, c->key, true);
                    }
                }
                else
                {
                    focus_on(*s, s->focus, false);
                }
            }
        }

        // --- the keys and the pad

        // on the screen, upright
        rect_t drawn_rect(const shown_t& s, const control_t& c)
        {
            const rect_t r = whole_pixels(s.items[c.node]);
            rect_t out = {
                {1e9f,  1e9f },
                {-1e9f, -1e9f}
            };
            for (const vec2 corner : {
                     r.min, vec2{r.max.x, r.min.y},
                      r.max, vec2{r.min.x, r.max.y}
            })
            {
                const vec2 p = through(s.list.states[c.state], corner);
                out.min = {std::min(out.min.x, p.x), std::min(out.min.y, p.y)};
                out.max = {std::max(out.max.x, p.x), std::max(out.max.y, p.y)};
            }
            return out;
        }

        u32 scroller_of(const shown_t& s, u32 node)
        {
            do { node = s.nodes[node].parent; } while (node != NONE && s.nodes[node].scroll == NONE);
            return node;
        }

        // those of an open list, else all outside of lists
        template <typename F>
        void each_reachable(shown_t& s, F&& fn)
        {
            const u32 list = open_list(s);
            for (control_t& c : s.controls)
            {
                if (usable(s, c) && (list == NONE || below(s, c.node, list))) { fn(c); }
            }
        }

        struct next_t
        {
            const control_t* best = nullptr;
            // the furthest the other way beside it
            const control_t* around = nullptr;
        };

        // the nearest that way, more across it counting double. inside: only those in this scrolling element, seen or
        // not; NONE: all that is seen
        next_t next_in(shown_t& s, const control_t& from, const way_t& way, u32 inside)
        {
            const u32 a = way.axis;
            const u32 b = 1 - a;
            const rect_t r = drawn_rect(s, from);
            next_t next;
            f32 least = 1e9f;
            f32 furthest = 0.0f;
            each_reachable(s,
                           [&](const control_t& c)
                           {
                               if (c.key == from.key || (inside != NONE && !below(s, c.node, inside))) { return; }
                               rect_t o = drawn_rect(s, c);
                               if (const u32 list = scroller_of(s, c.node); list != NONE && list != inside)
                               {
                                   const rect_t& clip = s.list.states[c.state].clip;
                                   for (const u32 i : {0u, 1u})
                                   {
                                       o.min[i] = std::max(o.min[i], clip.min[i]);
                                       o.max[i] = std::min(o.max[i], clip.max[i]);
                                       if (o.min[i] >= o.max[i]) { return; }
                                   }
                               }
                               const f32 centre = ((o.min[a] + o.max[a]) - (r.min[a] + r.max[a])) * 0.5f * way.sign;
                               const f32 edge = way.sign > 0.0f ? o.min[a] - r.max[a] : r.min[a] - o.max[a];
                               const f32 apart = std::max({o.min[b] - r.max[b], r.min[b] - o.max[b], 0.0f});
                               const f32 middle = std::abs((o.min[b] + o.max[b]) - (r.min[b] + r.max[b])) * 0.5f;
                               // half of itself may lie beside it
                               const f32 size = std::min(o.max[a] - o.min[a], r.max[a] - r.min[a]);
                               if (centre > 0.0f && edge > -0.5f * size)
                               {
                                   const f32 far = std::max(edge, 0.0f) + 2.0f * apart + 0.1f * middle;
                                   if (far < least)
                                   {
                                       least = far;
                                       next.best = &c;
                                   }
                               }
                               else if (centre < 0.0f && apart <= 0.0f && -centre > furthest)
                               {
                                   furthest = -centre;
                                   next.around = &c;
                               }
                           });
            return next;
        }

        // a scrolling list goes on to its end before what is beside it; around: into one at its other end
        const control_t* next_control(shown_t& s, const control_t& from, const way_t& way)
        {
            for (u32 list = scroller_of(s, from.node); list != NONE; list = scroller_of(s, list))
            {
                if (const control_t* c = next_in(s, from, way, list).best) { return c; }
            }
            const next_t next = next_in(s, from, way, NONE);
            if (next.best || !next.around) { return next.best; }
            const u32 list = scroller_of(s, next.around->node);
            const control_t* end = list != NONE ? next_in(s, from, way, list).around : nullptr;
            return end ? end : next.around;
        }

        const control_t* focused_control(shown_t& s)
        {
            const control_t* found = nullptr;
            const control_t* first = nullptr;
            each_reachable(s,
                           [&](const control_t& c)
                           {
                               if (!first) { first = &c; }
                               if (c.key == s.focus) { found = &c; }
                           });
            return found ? found : first;
        }

        void go(shown_t& s, const way_t& way)
        {
            const control_t* c = focused_control(s);
            if (!c) { return; }
            // the first press shows where it is
            if (!s.focus_seen || s.focus != c->key)
            {
                go_on(s, c->key);
                s.reveal = c->key;
                return;
            }
            const content_t& content = s.nodes[c->node].content;
            if (way.axis == 0 && content.control == control_e::SLIDER)
            {
                const f32 whole = std::abs(content.range.y - content.range.x);
                const f32 step = content.step > 0.0f && whole > 0.0f ? content.step / whole : SLIDER_PART;
                slide(s, c->node, part_of(content) + step * way.sign);
                return;
            }
            if (way.axis == 0 && content.control == control_e::CHOICE)
            {
                next_item(s, c->node, way.sign > 0.0f ? 1 : -1, false);
                return;
            }
            if (const control_t* next = next_control(s, *c, way))
            {
                go_on(s, next->key);
                s.reveal = next->key;
            }
        }

        // the way pressed, or held long enough to count again
        const way_t* pressed_way(const world_t& world, f32 dt)
        {
            for (i32 i = 0; i < 4; i++)
            {
                if (!input::pressed(world, g_ways[i].action)) { continue; }
                g_player.way = i;
                g_player.repeat_in = REPEAT_FIRST;
                return &g_ways[i];
            }
            if (g_player.way < 0) { return nullptr; }
            if (!input::held(world, g_ways[g_player.way].action))
            {
                g_player.way = -1;
                return nullptr;
            }
            g_player.repeat_in -= dt;
            if (g_player.repeat_in > 0.0f) { return nullptr; }
            // a hitch counts once
            g_player.repeat_in = std::max(g_player.repeat_in + REPEAT_NEXT, 0.0f);
            return &g_ways[g_player.way];
        }

        void take_keys(const world_t& world, shown_t& s, f32 dt)
        {
            const way_t* way = pressed_way(world, dt);
            const bool confirm = input::pressed(world, g_confirm);
            if (way || confirm)
            {
                // from where the pointer was
                g_player.pointer = false;
                g_player.pointer_way = 0.0f;
            }
            if (way) { go(s, *way); }
            if (confirm)
            {
                const control_t* c = focused_control(s);
                if (c && s.focus_seen && s.focus == c->key)
                {
                    if (g_player.holding == 0)
                    {
                        s.pressed = c->key;
                        s.recheck = true;
                    }
                    use(s, *c);
                }
                else if (c)
                {
                    focus_on(s, c->key, true);
                    s.reveal = c->key;
                }
            }
            else if (s.pressed != 0 && g_player.holding == 0 && !input::held(world, g_confirm))
            {
                s.pressed = 0;
                s.recheck = true;
            }
            if (input::pressed(world, g_back))
            {
                if (s.open != 0) { close_choice(s); }
                else
                {
                    s.back = true;
                }
            }
        }

        void move_scrolls(shown_t& s, f32 dt)
        {
            for (scroll_t& scroll : s.scrolls)
            {
                if (scroll.at == scroll.target) { continue; }
                scroll.at += (scroll.target - scroll.at) * (1.0f - std::exp(-SCROLL_RATE * dt));
                if (std::abs(scroll.target - scroll.at) < 0.5f) { scroll.at = scroll.target; }
                scrolled(s, scroll);
            }
        }

        // polled in vain once: said once
        const event_t* event_at(instance_t instance, const name_t& element)
        {
            shown_t* s = find(instance);
            const node_t* node = s ? node_of(*s, element) : nullptr;
            if (!node) { return nullptr; }
            const control_e own = node->content.control;
            const u32 said = element.hash ^ 0x9e3779b9u;
            if ((own == control_e::NONE || own == control_e::HANDLE || own == control_e::LIST) &&
                !holds(s->warned, said))
            {
                s->warned.push_back(said);
                TAU_LOG_WARN("UI", "'{}' in {} is no control: its Control is None", element.text,
                             assets::path_of(s->document));
            }
            const auto e = std::ranges::find(s->events, element.hash, &event_t::path);
            return e != s->events.end() ? &*e : nullptr;
        }
    } // namespace

    namespace detail
    {
        const control_t* control_by(const shown_t& s, u32 key)
        {
            const auto it = key != 0 ? std::ranges::find(s.controls, key, &control_t::key) : s.controls.end();
            return it != s.controls.end() ? &*it : nullptr;
        }

        u32 open_list(const shown_t& s)
        {
            const control_t* c = control_by(s, s.open);
            return c && s.nodes[c->node].content.control == control_e::CHOICE ? list_of(s, c->node) : NONE;
        }

        u32 drawn_list(const shown_t& s)
        {
            if (const u32 open = open_list(s); open != NONE) { return open; }
            for (const leaving_t& l : s.leaving)
            {
                if (s.nodes[l.node].content.control == control_e::LIST) { return l.node; }
            }
            return NONE;
        }

        void check_controls(shown_t& s)
        {
            s.recheck = false;
            for (u32 i = 0; i < s.controls.size(); i++)
            {
                control_t& c = s.controls[i];
                const node_t& node = s.nodes[c.node];
                c.disabled = false;
                for (u32 up = c.node; up != NONE && !c.disabled; up = s.nodes[up].parent)
                {
                    c.disabled = !s.nodes[up].content.enabled;
                }

                bool on = part_of(node.content) >= 0.5f && node.content.control != control_e::SLIDER;
                if (node.content.control == control_e::CHOICE) { on = s.open == c.key; }
                if (node.item != NONE && s.nodes[node.parent].content.control == control_e::LIST)
                {
                    const node_t& choice = s.nodes[s.nodes[node.parent].parent];
                    on = static_cast<i64>(choice.content.value + 0.5f) == static_cast<i64>(node.item);
                }
                u8 states = on ? ON : 0;
                if (c.disabled) { states |= DISABLED; }
                else
                {
                    if (s.focus_seen && s.focus == c.key) { states |= FOCUSED; }
                    if (s.pressed == c.key) { states |= PRESSED; }
                }
                if (s.forced == c.key) { states = s.forced_states; }
                if (states == c.states) { continue; }
                c.states = states;
                for (u32 n = c.node; n < node.end; n++)
                {
                    if (s.nodes[n].control == i) { restyle(s, n); }
                }
            }
        }

        void reveal(shown_t& s)
        {
            const control_t* c = control_by(s, s.reveal);
            s.reveal = 0;
            const bool now = s.reveal_now;
            s.reveal_now = false;
            if (!c || s.items[c->node].hidden) { return; }
            rect_t rect = whole_pixels(s.items[c->node]);
            for (u32 up = s.nodes[c->node].parent; up != NONE; up = s.nodes[up].parent)
            {
                if (s.nodes[up].scroll == NONE) { continue; }
                scroll_t& scroll = s.scrolls[s.nodes[up].scroll];
                const u32 a = s.items[up].stack == stack_e::ROW ? 0 : 1;
                const rect_t in = inside_of(s.items[up]);
                // larger than the room: its start
                f32 target = std::max(scroll.target, rect.max[a] - in.max[a]);
                target = std::clamp(std::min(target, rect.min[a] - in.min[a]), 0.0f, scroll.most);
                scroll.target = target;
                if (now)
                {
                    scroll.at = target;
                    scrolled(s, scroll);
                }
                rect.min[a] -= target;
                rect.max[a] -= target;
            }
        }

        void let_go(shown_t& s)
        {
            s.events.clear();
            s.back = false;
            if (s.open == 0 && s.pressed == 0 && !s.focus_seen) { return; }
            shut(s);
            s.pressed = 0;
            s.focus_seen = false;
            if (g_player.holding == s.id) { g_player.holding = 0; }
        }

        void take_input(world_t& world, f32 real_dt)
        {
            if (!world.simulating())
            {
                g_player = {};
                return;
            }
            ZoneScopedN("UI input");
            shown_t* modal = nullptr;
            for (const auto& s : all_shown())
            {
                s->events.clear();
                s->back = false;
                if (in_use(*s) && is_modal(*s) && (!modal || s->layer >= modal->layer)) { modal = s.get(); }
            }
            if (all_shown().empty())
            {
                g_player.over = false;
                if (g_player.modal != 0) { input::detail::set_ui(false, false); }
                g_player.modal = 0;
                return;
            }

            // by what the player used last; letting the pointer go may move it
            if (modal && g_player.modal == 0)
            {
                g_player.pointer = input::last_device() == input::device_e::KEYBOARD_MOUSE;
                g_player.pointer_way = -1e9f;
            }
            else
            {
                g_player.pointer_way = std::max(g_player.pointer_way - POINTER_STILL * real_dt, 0.0f);
            }
            if (const u32 now = modal ? modal->id : 0; now != g_player.modal)
            {
                g_player.modal = now;
                for (const auto& s : all_shown())
                {
                    if (s.get() != modal) { focus_on(*s, s->focus, false); }
                }
            }

            const vec2 moved = input::mouse_delta();
            g_player.pointer_way += std::abs(moved.x) + std::abs(moved.y);
            if (!modal || g_player.pointer_way >= POINTER_USED) { g_player.pointer = true; }

            const VkExtent2D output = renderer::frame::next_extent();
            const vec2 view = input::view_size();
            const bool has_input = input::has_focus() && view.x > 0.0f && view.y > 0.0f;
            const bool free = has_input && (modal || input::cursor() != input::cursor_e::LOCKED) &&
                              (g_player.holding != 0 || input::mouse_in_view());
            const vec2 at = input::mouse_position();
            const vec2 pointer = {at.x * static_cast<f32>(output.width) / std::max(view.x, 1.0f),
                                  at.y * static_cast<f32>(output.height) / std::max(view.y, 1.0f)};
            take_pointer(pointer, free);

            // before the keys: their actions are on from here
            input::detail::set_ui(modal != nullptr, modal != nullptr && !g_player.pointer);
            if (modal && has_input)
            {
                // the keys and the pad see at once where they are
                if (const control_t* c = !g_player.pointer && !modal->focus_seen ? focused_control(*modal) : nullptr)
                {
                    focus_on(*modal, c->key, true);
                    modal->reveal = c->key;
                }
                take_keys(world, *modal, real_dt);
            }
            for (const auto& s : all_shown()) { move_scrolls(*s, real_dt); }
        }
    } // namespace detail

    bool clicked(instance_t instance, const name_t& element)
    {
        const event_t* e = event_at(instance, element);
        return e && e->clicked;
    }

    std::optional<u32> clicked_item(instance_t instance, const name_t& list)
    {
        shown_t* s = find(instance);
        if (!s || !node_of(*s, list)) { return std::nullopt; }
        for (const event_t& e : s->events)
        {
            if (e.clicked && e.list == list.hash) { return e.item; }
        }
        return std::nullopt;
    }

    bool changed(instance_t instance, const name_t& element)
    {
        const event_t* e = event_at(instance, element);
        return e && e->changed;
    }

    f32 value(instance_t instance, const name_t& element)
    {
        shown_t* s = find(instance);
        const node_t* node = s ? node_of(*s, element) : nullptr;
        return node ? node->content.value : 0.0f;
    }

    bool back(instance_t instance)
    {
        const shown_t* s = find(instance);
        return s && s->back;
    }

    void focus(instance_t instance, const name_t& element)
    {
        if (shown_t* s = find(instance))
        {
            focus_on(*s, element.hash, !g_player.pointer);
            s->reveal = element.hash;
        }
    }

    bool focused(instance_t instance, const name_t& element)
    {
        const shown_t* s = find(instance);
        return s && s->focus_seen && s->focus == element.hash;
    }

    bool pointer_over() { return g_player.over; }
} // namespace tau::ui
