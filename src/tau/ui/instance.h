#pragma once

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/ui/document.h"
#include "tau/ui/draw_list.h"
#include "tau/ui/layout.h"
#include "tau/ui/text.h"

#include <algorithm>
#include <memory>
#include <vector>

// a document on the screen: instance.cpp makes it from its assets, lays it out and draws it, controls.cpp is what the
// player does with it. The editor's document view keeps one of its own
namespace tau::ui::detail
{
    constexpr u32 NONE = UINT32_MAX;

    // what has to be made again, each with all after it
    enum dirty_e : u8
    {
        CLEAN = 0,
        STATES = 1,
        QUADS = 2,
        LAYOUT = 4,
        // what texts take from their parents
        INHERIT = 8,
        BUILD = 16,
    };

    // what a control is, in the order its style's values go over one another
    enum control_state_e : u8
    {
        ON = 1,
        FOCUSED = 2,
        PRESSED = 4,
        DISABLED = 8,
    };

    // a style's values an element takes, in order; states 0: always
    struct source_t
    {
        const style_t* values = nullptr;
        u8 states = 0;
    };

    // the way from an element to one in it: the place among its own children, or among those of a document it is
    // replaced by (level 1), that one's root by (2) ...
    constexpr u32 child_step(u32 level, u32 place) { return level << 24 | place; }
    constexpr u32 step_level(u32 step) { return step >> 24; }
    constexpr u32 step_place(u32 step) { return step & 0xFFFFFFu; }

    struct node_t
    {
        u32 parent = NONE;
        u32 end = 0;
        // where it is written: child_step in its parent
        u32 step = 0;
        // its name's, 0: none
        u32 path = 0;
        // its place in its parent's items
        u32 item = NONE;
        // in shown_t::controls: the one it is or lies in
        u32 control = NONE;
        // in shown_t::scrolls
        u32 scroll = NONE;
        // in shown_t::sources; none: no state changes it
        u32 first_source = 0;
        u32 source_count = 0;

        content_t content;
        style_t style;
        // the text group before the parent's went under it
        text_style_t own_text;

        text_layout_t text;
        // its text, font or size changed since it was laid out
        bool text_changed = true;
        // the width it was laid out in, 0: in one piece
        f32 text_width = 0.0f;
        vec2 text_whole;
    };

    // changes by code and by the player, over the document's
    struct change_t
    {
        u32 path = 0;
        content_t content;
        data_ref_t<ui_style_t> style;
        style_t own;
    };

    struct named_t
    {
        u32 path = 0;
        u32 node = 0;
    };

    struct control_t
    {
        u32 node = 0;
        // the same one after the document was made again: its path, without one its place
        u32 key = 0;
        // what it is drawn under
        u32 state = 0;
        u8 states = 0;
        bool disabled = false;
    };

    struct scroll_t
    {
        u32 node = 0;
        u32 key = 0;
        // on the way to target
        f32 at = 0.0f;
        f32 target = 0.0f;
        // where its end is seen
        f32 most = 0.0f;
        // how far the bar goes from its first place
        f32 bar_way = 0.0f;
        // its children from here to there have their quads
        f32 drawn_from = 0.0f;
        f32 drawn_to = 0.0f;
        // the pointer does not go through it
        bool solid = true;
    };

    enum class state_kind_e : u8
    {
        EFFECT,
        // its contents end at its inside
        CLIP,
        // its contents, scrolled
        SCROLL,
        BAR,
        // an open list, out of every clip
        OPEN,
    };

    // a state of the draw list from 1 on: whose it is, which one it lies in
    struct own_state_t
    {
        u32 node = 0;
        u32 parent = 0;
        state_kind_e kind = state_kind_e::EFFECT;
    };

    // what stops the pointer, in drawing order
    struct solid_t
    {
        rect_t rect;
        u32 state = 0;
        u32 node = 0;
        // the scroll bar of node
        bool bar = false;
    };

    struct event_t
    {
        u32 path = 0;
        // an item's list, and which
        u32 list = 0;
        u32 item = 0;
        bool clicked = false;
        bool changed = false;
    };

    struct data_dep_t
    {
        asset_handle_t asset;
        u32 version = 0;
    };

    struct shown_t
    {
        u32 id = 0;
        data_ref_t<ui_document_t> document;
        i32 layer = 0;
        bool visible = true;

        std::vector<change_t> changes;

        u8 dirty = BUILD;
        // INHERIT: the elements it is for
        u32 inherit_first = NONE;
        u32 inherit_end = 0;
        // all it needs had loaded once
        bool ready = false;
        // some font or image is still to come
        bool waiting = false;
        bool modal = false;
        std::vector<data_dep_t> documents;
        std::vector<asset_handle_t> assets;
        std::vector<node_t> nodes;
        std::vector<source_t> sources;
        std::vector<layout_item_t> items;
        // by path
        std::vector<named_t> names;
        std::vector<control_t> controls;
        std::vector<scroll_t> scrolls;
        std::vector<own_state_t> states;
        std::vector<solid_t> solids;
        draw_list_t list;
        // around the whole document, on it all other states build: the editor's zoom; set_view changes it
        state_t view;
        // made from its assets this often
        u32 builds = 0;
        vec2 extent;
        vec2 reference = {1.0f, 1.0f};
        f32 scale = 1.0f;
        std::vector<u32> warned;

        // the player's; controls by their keys, 0: none
        u32 focus = 0;
        bool focus_seen = false;
        u32 pressed = 0;
        // the CHOICE whose list is open
        u32 open = 0;
        // the editor's: this control is in these states, whatever it is
        u32 forced = 0;
        u8 forced_states = 0;
        // some control's states may differ from what is drawn
        bool recheck = true;
        // scrolled to once laid out, at once or on the way
        u32 reveal = 0;
        bool reveal_now = false;
        bool back = false;
        std::vector<event_t> events;
    };

    template <typename T>
    bool holds(const std::vector<T>& list, const T& value)
    { return std::ranges::find(list, value) != list.end(); }

    // --- instance.cpp

    // in the order they were opened
    std::vector<std::unique_ptr<shown_t>>& all_shown();
    shown_t* find(instance_t instance);
    // null: it has none, said once
    node_t* node_of(shown_t& s, const name_t& name);
    change_t& change_of(shown_t& s, u32 path);
    u32 value_field();
    // made, laid out and its quads drawn, as far as something changed; ready once all it needs has loaded
    TAU_ENGINE_API void refresh(shown_t& s, vec2 extent, f32 scale);
    TAU_ENGINE_API void set_view(shown_t& s, const state_t& view);
    // its styles' values again, by the states its control is in
    void restyle(shown_t& s, u32 index);
    // it was moved: only its state, unless that shows children without quads
    void scrolled(shown_t& s, const scroll_t& scroll);
    // its content's value is another
    void value_changed(shown_t& s, node_t& node);
    // 0 .. 1 of its range
    f32 part_of(const content_t& content);
    // where it lies, without its state
    TAU_ENGINE_API rect_t whole_pixels(const layout_item_t& item);
    TAU_ENGINE_API rect_t inside_of(const layout_item_t& item);
    TAU_ENGINE_API vec2 through(const state_t& state, vec2 p);
    // the way back; false: the state is flat
    TAU_ENGINE_API bool back_through(const state_t& state, vec2 p, vec2& out);

    // --- controls.cpp

    const control_t* control_by(const shown_t& s, u32 key);
    // the list of the CHOICE that is open, NONE: none is
    u32 open_list(const shown_t& s);
    // its controls' states to their styles
    void check_controls(shown_t& s);
    // scrolls to what the focus went to, after the layout
    void reveal(shown_t& s);
    // it is no longer shown
    void let_go(shown_t& s);
} // namespace tau::ui::detail
