#pragma once

#include "imgui.h"
#include "tau/defines.h"
#include "tau/math.h"

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// a canvas for graphs of any kind: the window draws its nodes each frame, their rows with the Inspector's widgets; the
// canvas moves, zooms and selects, drags nodes, links and the parts of a node, and says what came of it (events_t)
namespace tau::editor::node_canvas
{
    // an end of a link: a node or a part of one, and the pin's name there, hashed
    struct pin_t
    {
        u32 node = 0;
        u32 name = 0;
        bool output = false;

        bool operator==(const pin_t&) const = default;
    };

    struct link_t
    {
        pin_t from;
        pin_t to;

        bool operator==(const link_t&) const = default;
    };

    // a part's place: the index in a list of a node's
    struct place_t
    {
        u32 node = 0;
        u32 list = 0;
        u32 index = 0;

        bool operator==(const place_t&) const = default;
    };

    // what the mouse did this frame; the window changes the graph by it
    struct events_t
    {
        // the selected nodes, let go this far from where they were, over a group that does not have them all (0: none)
        std::optional<vec2> moved;
        u32 into = 0;
        // a press or a box selected something, again or anew
        bool picked = false;
        // a link drawn, and one taken off its input (both: moved to another one)
        std::optional<link_t> linked;
        std::optional<link_t> unlinked;
        // a link let go over nothing, with this end
        std::optional<pin_t> loose;
        // a part let go there, by the places as they are
        std::optional<place_t> placed;
        u32 part = 0;
        std::optional<bool> folded;
        std::optional<std::string> renamed;
        // of folded and renamed
        u32 node = 0;
        // right click: on a node or part (0: none), a pin
        bool menu = false;
        u32 menu_node = 0;
        std::optional<pin_t> menu_pin;
        // of loose and menu, in the graph
        vec2 at;
    };

    // a window's canvas, kept by it. Points of the graph are pixels at zoom 1 and UI scale 1
    struct canvas_t
    {
        // nodes, parts of them, groups (with their nodes, after them), links by their input
        std::vector<u32> selected;
        std::vector<pin_t> selected_links;

        // the graph's at the view's left top corner
        vec2 corner;
        // each a quarter of a doubling
        i32 zoom_step = 0;
        // so much of the view's right bottom corner lies under something, in pixels: nodes are shown beside it
        vec2 covered;

        // whether a link may be at all: the pins it may not go to are faded while it is dragged
        std::function<bool(const link_t&)> fits;
        // why the pin under the mouse does not take it, empty: it does
        std::function<std::string(const link_t&)> refuses;
        // whether a part may stand in a list
        std::function<bool(u32 part, const place_t&)> takes;

        bool is_selected(u32 id) const;
        void select(u32 id);
        void clear_selection();
        // over the others
        void raise(u32 id);
        // its title becomes a field
        void rename(u32 id, std::string_view name);
        // the view on all nodes, or the selected ones, once their sizes are known
        void show_all();
        void show_selected();
        // a new graph: nothing of the old one stays, the view where it can be read
        void reset();
        // of the last frame; none: not drawn yet
        std::optional<vec2> size_of(u32 id) const;

        enum class rect_e : u8
        {
            NODE,
            PART,
            GROUP,
        };
        // of a node, a part or a group's frame as last drawn, in the graph
        struct rect_t
        {
            vec2 min;
            vec2 max;
            rect_e kind = rect_e::NODE;
            u32 frame = 0;
            // later ones over the earlier; and as they were raised
            u32 drawn = 0;
            u64 order = 0;
        };
        struct drawn_pin_t
        {
            pin_t pin;
            ImVec2 at;
            // a link let go anywhere on it
            ImVec2 row_min;
            ImVec2 row_max;
            ImU32 color = 0;
            bool faded = false;
        };
        struct drawn_link_t
        {
            link_t link;
            ImU32 color = 0;
        };
        struct drawn_slot_t
        {
            place_t place;
            ImVec2 from;
            f32 right = 0.0f;
        };
        enum class drag_e : u8
        {
            NONE,
            // not moved far enough yet
            PRESSED,
            MOVE,
            PART,
            LINK,
            BOX,
        };
        struct drag_t
        {
            drag_e kind = drag_e::NONE;
            // 0: the canvas itself
            u32 id = 0;
            rect_e of = rect_e::NODE;
            // selected already: alone if it is not dragged
            bool again = false;
            // where in the graph it began, where the node was, how far it is now
            vec2 from;
            vec2 at;
            vec2 by;
            std::string label;
            // LINK: the end that stays, the link it was taken off
            pin_t pin;
            std::optional<link_t> taken;
            // BOX
            std::vector<u32> before;
        };
        // a drag under way ends where it began
        bool cancel_drag();

        // the canvas's own
        std::unordered_map<u32, rect_t> rects;
        std::vector<drawn_pin_t> pins;
        std::vector<drawn_link_t> links;
        std::vector<drawn_link_t> links_before;
        std::vector<drawn_slot_t> slots;
        // the title of a group's frame that is under the mouse, the frame dragged nodes would go into
        u32 on_group = 0;
        u32 into = 0;
        drag_t drag;
        // the button that moves the view, -1: none
        i32 pan = -1;
        f32 wheel = 0.0f;
        u64 last_order = 0;
        u32 frame = 0;
        enum class show_e : u8
        {
            AS_IS,
            // all, but not too small to read: from the left top corner then
            START,
            ALL,
            SELECTED,
            // of the one to be renamed
            TITLE,
        };
        show_e show = show_e::AS_IS;
        // false: this frame only finds the sizes
        bool measured = false;
        u32 renaming = 0;
        bool rename_focus = false;
        char rename_text[128] = {};
        // the title the mouse is on, until its tooltip shows
        u32 hinted = 0;
        u32 hint_frame = 0;
        f32 hint_after = 0.0f;
        // refuses' last answer
        std::optional<link_t> asked;
        std::string answer;
    };

    struct title_t
    {
        std::string_view icon;
        std::string_view label;
        // over the label while it is hovered
        std::string_view tooltip;
        // of the line, 0: plain
        ImU32 color = 0;
        // empty: it can not be renamed. The field starts with it
        const std::string* name = nullptr;
        bool can_fold = true;
        bool folded = false;
        // what is wrong with it, a line each; empty: nothing
        std::string_view wrong;
    };

    // a frame around some of the nodes: dragged by its title, it takes them along; nodes let go over it join it
    struct group_t
    {
        std::string_view label;
        // it can be renamed, the field starts with it
        const std::string* name = nullptr;
        // under the title
        std::string_view comment;
        ImU32 color = 0;
        std::span<const u32> nodes;
    };

    // the rest of the window
    void begin(canvas_t& canvas, const char* id);
    events_t end();

    // after begin, before the nodes; it fits them as they were last drawn
    void group(u32 id, const group_t& group);
    // how far a frame is from its nodes: left and right, above them (its title, the comment), below
    struct inset_t
    {
        f32 side = 0.0f;
        f32 top = 0.0f;
        f32 bottom = 0.0f;
    };
    inset_t group_inset(const canvas_t& canvas, u32 id, std::span<const u32> nodes);

    // between begin and end, those drawn later on top; the last pressed one goes there (order)
    u64 order_of(const canvas_t& canvas, u32 id);
    // width in font heights
    void begin_node(u32 id, vec2 at, f32 width, const title_t& title);
    void end_node();

    // in a node: a list of parts (steps) that are dragged from place to place
    void begin_list(u32 list);
    void end_list();
    void begin_part(u32 id, const title_t& title);
    void end_part();

    // the next line of a node, this many frame heights high, for widgets laid out by widgets::label_column; false: out
    // of view or too small to read
    bool row(f32 lines = 1.0f);
    // at the edge of the last line, a title's too, drawn or not; true: the mouse rests on it
    bool pin(u32 name, bool output, ImU32 color, bool linked);
    void link(const link_t& link, ImU32 color);

    // while one is begun
    vec2 to_graph(ImVec2 screen);

    f32 zoom_of(i32 step);
} // namespace tau::editor::node_canvas
