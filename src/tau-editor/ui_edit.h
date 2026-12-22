#pragma once

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/reflection.h"
#include "tau/ui/document.h"
#include "tau/ui/instance.h"

#include <span>
#include <string>
#include <vector>

namespace tau
{
    struct world_t;
    struct editor_context_t;
} // namespace tau

// the open UI document: its elements as a list, the selected one, what changes them (an undo step each), its values in
// the Inspector. The window is panels/ui_document.cpp
namespace tau::editor::ui_edit
{
    constexpr u32 NONE = ui::detail::NONE;

    struct entry_t
    {
        u32 parent = NONE;
        u32 end = 0;
        u32 depth = 0;
        // its way from its parent (ui::detail::child_step)
        u32 step = 0;
        // valid until the next sync
        const ui::element_t* element = nullptr;
        // written in a document inside this one: the entry whose overrides change it
        u32 host = NONE;
        // its name for those overrides, empty: they do not reach it
        std::string path;
        // its first one in shown().nodes
        u32 node = NONE;
        // stays across edits
        u64 key = 0;
        // one before it has its name
        bool clash = false;
    };

    enum class preset_e : u8
    {
        BOX,
        COLUMN,
        ROW,
        OVERLAY,
        TEXT,
        IMAGE,
        BAR,
        BUTTON,
        TOGGLE,
        SLIDER,
        CHOICE,
        LIST,
        COUNT,
    };
    const char* label_of(preset_e preset);

    void init(editor_context_t& ctx);
    void open(editor_context_t& ctx, const std::string& vfs);
    void close();
    // loaded or on its way
    bool is_open();
    // an invalid one until it has loaded
    asset_handle_t document();

    // laid out for an output this large
    void set_output(vec2 size);
    vec2 output();
    // the selected control as it is in these states (ui::detail::control_state_e; ON opens a choice)
    void set_states(u8 states);
    u8 states();
    // once out to its hidden values and in again, where some element has them
    void show_way();
    bool has_way();

    // before the rest is read: after an edit, an undo or a reload all is made again. False: nothing to show yet
    bool sync();
    // in document order, 0 the root
    std::span<const entry_t> entries();
    ui::detail::shown_t& shown();
    // the entry of each of its nodes
    std::span<const u32> entry_of_node();

    // NONE: the document itself
    u32 selected();
    void select(editor_context_t& ctx, u32 entry);
    bool is_own(u32 entry);
    std::string_view icon_of(u32 entry);
    // its name, else what it is
    std::string label_of(u32 entry);

    // where new elements go: into the selected one, or after it where it takes none
    struct place_t
    {
        u32 parent = 0;
        u32 index = 0;
    };
    place_t place_for_new();
    // a place in it, or beside it
    place_t place_in(u32 entry);
    place_t place_at(u32 entry, bool after);

    void add(world_t& world, editor_context_t& ctx, preset_e preset, const place_t& at);
    // an element for an asset, in it or (a style, a font) on it; at: where in an overlay, from its left top corner
    bool can_drop(const std::string& vfs);
    void drop(world_t& world, editor_context_t& ctx, const std::string& vfs, u32 entry, const vec2* at = nullptr);
    void rename(world_t& world, u32 entry, const std::string& name);
    void move(world_t& world, editor_context_t& ctx, u32 entry, const place_t& to);
    bool can_move(u32 entry, const place_t& to);
    void wrap(world_t& world, u32 entry, preset_e container);

    // what an element, or the override of one inside another document, sets
    ui::override_t values_of(u32 entry);
    // in place, between begin_edit (each frame, before) and the end of the drag: one step
    void begin_edit(world_t& world);
    void set_values(world_t& world, u32 entry, const ui::override_t& values, std::string_view label);

    template <auto Value>
    u32 field_of()
    {
        using group = typename reflection::detail::member_t<decltype(Value)>::owner;
        static const u32 index = []
        {
            const reflection::type_t& type = *reflection::type_of<group>();
            u32 i = 0;
            while (type.fields[i].offset != reflection::detail::offset_of<Value>()) { i++; }
            return i;
        }();
        return index;
    }

    // one value of a partial struct, set
    template <auto Value>
    void put(typename reflection::detail::member_t<decltype(Value)>::owner& group,
             const typename reflection::detail::member_t<decltype(Value)>::type& value)
    {
        group.*Value = value;
        group.set.add(field_of<Value>());
    }

    template <auto Value>
    bool has(const typename reflection::detail::member_t<decltype(Value)>::owner& group)
    { return group.set.has(field_of<Value>()); }
} // namespace tau::editor::ui_edit
