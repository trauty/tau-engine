#pragma once

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/entity.h"
#include "tau/hash.h"
#include "tau/math.h"
#include "tau/reflection.h"
#include "tau/tween.h"
#include "tau/ui/draw_list.h"
#include "tau/ui/text.h"

#include <fmt/format.h>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tau
{
    struct sound_t;
    struct ui_document_t;
    struct ui_style_t;
} // namespace tau

// what is on the screen as documents: trees of elements in data assets, laid out and drawn by the engine, changed from
// code by the elements' names. Main thread
namespace tau::ui
{
    enum class unit_e : u8
    {
        // as large as what is inside
        AUTO,
        // of the document's reference size
        PIXELS,
        // of the parent's inside
        PERCENT,
        // its share of what the others leave
        GROW,
    };

    struct length_t
    {
        unit_e unit = unit_e::AUTO;
        f32 value = 0.0f;

        bool operator==(const length_t&) const = default;
    };

    constexpr length_t px(f32 value) { return {unit_e::PIXELS, value}; }
    constexpr length_t percent(f32 value) { return {unit_e::PERCENT, value}; }
    constexpr length_t grow(f32 share = 1.0f) { return {unit_e::GROW, share}; }

    // how an element places its children
    enum class stack_e : u8
    {
        COLUMN,
        ROW,
        // over one another, each at its anchor
        OVERLAY,
    };

    // along the stack
    enum class justify_e : u8
    {
        START,
        CENTER,
        END,
        // the free space between them
        SPREAD,
    };

    // across it
    enum class align_e : u8
    {
        START,
        CENTER,
        END,
        // AUTO sizes become the whole inside
        STRETCH,
    };

    enum class fit_e : u8
    {
        STRETCH,
        // whole, in its proportions
        CONTAIN,
        // the box full, in its proportions, the rest cut off
        COVER,
    };

    enum class text_side_e : u8
    {
        TOP,
        CENTER,
        BOTTOM,
    };

    // what the player can do with an element
    enum class control_e : u8
    {
        NONE,
        // clicked()
        BUTTON,
        // a click takes its value to the other end of its range
        TOGGLE,
        // its value by dragging, or by left and right
        SLIDER,
        // its value is the place of one of its items, that one's text its own. A click opens its LIST, without one it
        // takes the next
        CHOICE,
        // in a SLIDER: lies at the value
        HANDLE,
        // in a CHOICE: over everything while it is open, its first child once for each item
        LIST,
    };

    // a style's groups: each knows which of its values are set (reflection's partial structs), the others come
    // from the style below it. Lengths are pixels at the document's reference size, colours sRGB with straight alpha

    struct layout_style_t
    {
        reflection::set_fields_t set;
        stack_e stack = stack_e::COLUMN;
        justify_e justify = justify_e::START;
        align_e align = align_e::START;
        length_t width;
        length_t height;
        f32 gap = 0.0f;
        // left, top, right, bottom
        vec4 padding;
        // 0: any
        vec2 min_size;
        vec2 max_size;
        // in an OVERLAY: 0 .. 1 of the parent's inside and of itself, {1, 0} is its right top corner in the parent's
        vec2 anchor;
        vec2 offset;
        // what is below it ends at its inside
        bool clip = false;
        // what is longer than its inside along the stack is moved by the wheel, the bar and the focus; clips too
        bool scroll = false;
    };

    struct box_style_t
    {
        reflection::set_fields_t set;
        vec4 color;
        // from the left top corner clockwise
        vec4 radii;
        f32 border = 0.0f;
        vec4 border_color;
        vec4 shadow_color;
        vec2 shadow_offset;
        f32 shadow_blur = 0.0f;
        // x the image
        vec4 image_color = {1.0f, 1.0f, 1.0f, 1.0f};
        fit_e image_fit = fit_e::STRETCH;
        // over the box from the left as far as the content's value: a progress bar
        vec4 fill_color;
        // where a scrolling element is, along its far edge while not all of it is seen
        vec4 bar_color;
        f32 bar_width = 6.0f;
    };

    // what an element does not set it takes from its parent
    struct text_style_t
    {
        reflection::set_fields_t set;
        // none: the engine's
        asset_t<font_t> font;
        f32 size = 24.0f;
        vec4 color = {1.0f, 1.0f, 1.0f, 1.0f};
        text_align_e align = text_align_e::LEFT;
        text_side_e side = text_side_e::CENTER;
        f32 line_spacing = 1.0f;
        f32 letter_spacing = 0.0f;
        u32 max_lines = 0;
        bool fixed_digits = false;
        f32 outline = 0.0f;
        vec4 outline_color = {0.0f, 0.0f, 0.0f, 1.0f};
        vec4 shadow_color;
        vec2 shadow_offset;
        f32 shadow_blur = 0.0f;
    };

    // over the element and all below it, the layout stays: changing it is nearly free, made for animation
    struct effect_style_t
    {
        reflection::set_fields_t set;
        f32 opacity = 1.0f;
        vec2 offset;
        // about its centre
        f32 scale = 1.0f;
        f32 rotation = 0.0f;
    };

    // how its values go to a state's (ui_style_t) and back: numbers, colours and lengths of one unit on the way, others
    // at once. In real time, a paused world does not hold it
    struct motion_style_t
    {
        reflection::set_fields_t set;
        // seconds, 0: at once
        f32 time = 0.0f;
        tween::ease_e ease = tween::ease_e::CUBIC_OUT;
        // seconds before it comes in from its hidden values
        f32 delay = 0.0f;
    };

    // a control's, on the mixer's ui_bus
    struct sound_style_t
    {
        reflection::set_fields_t set;
        // the pointer, the keys or the pad came onto it
        asset_t<sound_t> focus;
        asset_t<sound_t> click;
        // a SLIDER's, each step; without steps each 20th of its range
        asset_t<sound_t> change;
    };

    struct style_t
    {
        layout_style_t layout;
        box_style_t box;
        text_style_t text;
        effect_style_t effect;
        motion_style_t motion;
        sound_style_t sound;
    };

    struct content_t
    {
        reflection::set_fields_t set;
        std::string text;
        asset_t<texture_t> image;
        f32 value = 0.0f;
        // off: it takes no room either
        bool visible = true;
        control_e control = control_e::NONE;
        // off: it and all below it do nothing and take their styles' disabled values
        bool enabled = true;
        // what value goes from and to
        vec2 range = {0.0f, 1.0f};
        // a slider's values lie this far apart; 0: any
        f32 step = 0.0f;
        // its first child once for each, as that one's text: a list
        std::vector<std::string> items;
        // off: the pointer goes through it and all below it
        bool pointer = true;
    };

    // changes to an element of a document used in another one
    struct override_t
    {
        // its name there, "row/label" inside a document within it
        std::string element;
        content_t content;
        data_ref_t<ui_style_t> style;
        style_t own;
    };

    struct element_t
    {
        // what code and overrides call it
        std::string name;
        content_t content;
        // own goes over it
        data_ref_t<ui_style_t> style;
        style_t own;
        // its root takes this element's place, with this one's content, style and children over it
        data_ref_t<ui_document_t> document;
        std::vector<override_t> overrides;
        std::vector<element_t> children;
    };
} // namespace tau::ui

namespace tau
{
    // values several elements share
    struct ui_style_t
    {
        data_ref_t<ui_style_t> base;
        ui::style_t style;
        // over it by what the control is, later ones over earlier ones; an element takes those of the control it is or
        // lies in
        // a toggle's value is, a choice is open, an item is the picked one
        ui::style_t on;
        // under the pointer, or where the keys or the pad are
        ui::style_t focused;
        ui::style_t pressed;
        ui::style_t disabled;
        // while it is gone, over all others: it comes from there when it or what it lies in is shown, and goes there
        // before it is hidden or closed. This one's motion is for both ways
        ui::style_t hidden;
    };

    struct ui_document_t
    {
        // its lengths are pixels of an output this large; another output scales them all, by the side that fits less
        vec2 reference = {1920.0f, 1080.0f};
        // while it is shown it alone has the input: the pointer is free, the keys and the pad move its focus, the
        // game's actions see nothing (except those of input::UI_ACTIONS) and documents below it do not either
        bool modal = false;
        // fills the output where its size is AUTO
        ui::element_t root;
    };
} // namespace tau

namespace tau::ui
{
    // a document on the screen; once closed, calls on it do nothing
    struct instance_t
    {
        u32 id = 0;
        explicit operator bool() const { return id != 0; }
        bool operator==(const instance_t&) const = default;
    };

    // an element by its name, in a document within it "play/label"; of several with one name the first
    struct name_t
    {
        std::string_view text;
        u32 hash;

        constexpr name_t(const char* name) : name_t(std::string_view(name)) {}
        constexpr name_t(std::string_view name) : text(name), hash(hash_string(name)) {}
        constexpr name_t(const std::string& name) : name_t(std::string_view(name)) {}
        constexpr name_t(std::string_view name, u32 path) : text(name), hash(path) {}
    };

    // in a list's item, as in a document of its own: item("levels", 3) is "levels/3", item("levels", 3, "time") is
    // "levels/3/time"
    constexpr name_t item(const name_t& list, u32 index, std::string_view element = {})
    {
        u32 hash = list.hash;
        const auto add = [&hash](char c) { hash = (hash ^ static_cast<u8>(c)) * 16777619u; };
        add('/');
        u32 unit = 1;
        while (index / unit >= 10) { unit *= 10; }
        for (; unit > 0; unit /= 10) { add(static_cast<char>('0' + index / unit % 10)); }
        if (!element.empty())
        {
            add('/');
            for (const char c : element) { add(c); }
        }
        return {list.text, hash};
    }

    // shown until close() or the end of Play, higher layers over lower ones. Seen once all it needs has loaded
    TAU_ENGINE_API instance_t open(data_ref_t<ui_document_t> document, i32 layer = 0);
    TAU_ENGINE_API instance_t open(std::string_view path, i32 layer = 0);
    // gone for code and the player at once, on the screen once its hidden states are reached
    TAU_ENGINE_API void close(instance_t instance);
    // what an entity's ui_screen_t shows in Play; none without one
    TAU_ENGINE_API instance_t instance_of(entity_ref_t screen);

    // at a point of the world instead of over the whole output: as large as what is in it, its root's anchor on the
    // point (its middle, if not set), nearer ones over farther ones
    struct place_t
    {
        vec3 point;
        // metres from the camera; 0: any
        f32 range = 0.0f;
        // out of the view: held at its edge, this far inside (pixels of the reference size)
        bool keep_in_view = false;
        f32 margin = 40.0f;
    };
    TAU_ENGINE_API instance_t open_at(data_ref_t<ui_document_t> document, const place_t& place, i32 layer = -1);
    TAU_ENGINE_API instance_t open_at(std::string_view path, const place_t& place, i32 layer = -1);
    TAU_ENGINE_API void move_to(instance_t instance, vec3 point);
    // what an entity's ui_marker_t shows in Play
    TAU_ENGINE_API instance_t marker_of(entity_ref_t marker);

    // hidden, it keeps everything and costs nothing. A ui_screen_t's: its own visible decides
    TAU_ENGINE_API void set_visible(instance_t instance, bool visible);
    // every document's size on top of its reference: a player's setting
    TAU_ENGINE_API void set_scale(f32 scale);
    TAU_ENGINE_API f32 scale();

    // changes over what the document says, kept until reset() even when it is edited or was not loaded yet. The same
    // value again costs a comparison
    TAU_ENGINE_API void set_text(instance_t instance, const name_t& element, std::string_view text);
    TAU_ENGINE_API void set_image(instance_t instance, const name_t& element, asset_t<texture_t> image);
    TAU_ENGINE_API void set_value(instance_t instance, const name_t& element, f32 value);
    TAU_ENGINE_API void set_visible(instance_t instance, const name_t& element, bool visible);
    // over its own style; none: without one again
    TAU_ENGINE_API void set_style(instance_t instance, const name_t& element, data_ref_t<ui_style_t> style);
    TAU_ENGINE_API void set_enabled(instance_t instance, const name_t& element, bool enabled);
    // a list's or a CHOICE's
    TAU_ENGINE_API void set_items(instance_t instance, const name_t& element, std::span<const std::string_view> items);
    TAU_ENGINE_API void set_items(instance_t instance, const name_t& element, std::span<const std::string> items);
    TAU_ENGINE_API void reset(instance_t instance, const name_t& element);

    // what the player did this frame, polled in UPDATE or LATE (a paused world has no FIXED steps)

    // let go over it, or confirmed by a key or the pad; a TOGGLE and a CHOICE too
    TAU_ENGINE_API bool clicked(instance_t instance, const name_t& element);
    // which item of a list was clicked
    TAU_ENGINE_API std::optional<u32> clicked_item(instance_t instance, const name_t& list);
    // its value, by the player: set_value() does not count
    TAU_ENGINE_API bool changed(instance_t instance, const name_t& element);
    TAU_ENGINE_API f32 value(instance_t instance, const name_t& element);
    // back was pressed (Escape, B) and nothing in the document took it; what it does is the game's
    TAU_ENGINE_API bool back(instance_t instance);
    // where the keys and the pad are; the first control until one had it
    TAU_ENGINE_API void focus(instance_t instance, const name_t& element);
    // seen on it: by the keys, the pad or the pointer
    TAU_ENGINE_API bool focused(instance_t instance, const name_t& element);
    // some value of it or of what is in it is on its way, endless pulses aside; the whole document's, which counts from
    // set_visible() or close() on. Not on the screen: false
    TAU_ENGINE_API bool moving(instance_t instance, const name_t& element);
    TAU_ENGINE_API bool moving(instance_t instance);
    // over a document's box or control: its clicks and scrolls do not reach the game's actions
    TAU_ENGINE_API bool pointer_over();

    // a setting's control: shows value, takes the player's; true: value changed. A bool, a number, or an enum or index
    // for a CHOICE
    template <typename T>
        requires(std::is_arithmetic_v<T> || std::is_enum_v<T>)
    bool edit(instance_t instance, const name_t& element, T& value)
    {
        if (!changed(instance, element))
        {
            set_value(instance, element, static_cast<f32>(value));
            return false;
        }
        const f32 now = ui::value(instance, element);
        T next;
        if constexpr (std::is_same_v<T, bool>) { next = now != 0.0f; }
        else if constexpr (std::is_floating_point_v<T>) { next = static_cast<T>(now); }
        else
        {
            next = static_cast<T>(static_cast<i64>(now + (now < 0.0f ? -0.5f : 0.5f)));
        }
        const bool differs = next != value;
        value = next;
        return differs;
    }

    // set_text(hud, "speed", "{:.1f} m/s", speed), without an allocation
    template <typename... A>
        requires(sizeof...(A) > 0)
    void set_text(instance_t instance, const name_t& element, fmt::format_string<A...> format, A&&... args)
    {
        char buffer[256];
        const fmt::string_view text = format.get();
        const auto end = fmt::vformat_to_n(buffer, sizeof(buffer), text, fmt::make_format_args(args...));
        if (end.size <= sizeof(buffer)) { set_text(instance, element, std::string_view(buffer, end.size)); }
        else
        {
            set_text(instance, element, std::string_view(fmt::vformat(text, fmt::make_format_args(args...))));
        }
    }

    // for animate() and pulse()
    struct motion_t
    {
        // seconds, real ones
        f32 time = 0.2f;
        tween::ease_e ease = tween::ease_e::CUBIC_OUT;
        f32 delay = 0.0f;
    };

    namespace detail
    {
        enum class group_e : u8
        {
            LAYOUT,
            BOX,
            TEXT,
            EFFECT,
            MOTION,
            SOUND,
        };

        template <typename G>
        constexpr group_e group_of()
        {
            if constexpr (std::is_same_v<G, layout_style_t>) { return group_e::LAYOUT; }
            else if constexpr (std::is_same_v<G, box_style_t>) { return group_e::BOX; }
            else if constexpr (std::is_same_v<G, text_style_t>) { return group_e::TEXT; }
            else if constexpr (std::is_same_v<G, effect_style_t>) { return group_e::EFFECT; }
            else if constexpr (std::is_same_v<G, motion_style_t>) { return group_e::MOTION; }
            else
            {
                static_assert(std::is_same_v<G, sound_style_t>, "a value of a style's group: &ui::box_style_t::color");
                return group_e::SOUND;
            }
        }

        // values that can be on their way
        template <typename T>
        constexpr bool MOVES =
            std::is_same_v<T, f32> || std::is_same_v<T, vec2> || std::is_same_v<T, vec4> || std::is_same_v<T, length_t>;

        TAU_ENGINE_API void set_value_of(instance_t instance, const name_t& element, group_e group, u32 offset,
                                         const void* value);
        // times: 0 for good, NONE_BACK: it stays there
        constexpr u32 NONE_BACK = UINT32_MAX;
        TAU_ENGINE_API void move_value_of(instance_t instance, const name_t& element, group_e group, u32 offset,
                                          const void* value, const motion_t& how, u32 times);
    } // namespace detail

    // one value of its style: set<&ui::box_style_t::color>(hud, "timer", ui::color_t::hex(0xf38ba8))
    template <auto Value>
    void set(instance_t instance, const name_t& element,
             const typename reflection::detail::member_t<decltype(Value)>::type& value)
    {
        using group = typename reflection::detail::member_t<decltype(Value)>::owner;
        detail::set_value_of(instance, element, detail::group_of<group>(), reflection::detail::offset_of<Value>(),
                             &value);
    }

    // set(), on the way there from where it is: animate<&ui::effect_style_t::opacity>(hud, "hint", 0.0f, {.time =
    // 0.3f}). Not on the screen yet: at once
    template <auto Value>
        requires(detail::MOVES<typename reflection::detail::member_t<decltype(Value)>::type>)
    void animate(instance_t instance, const name_t& element,
                 const typename reflection::detail::member_t<decltype(Value)>::type& value, const motion_t& how = {})
    {
        using group = typename reflection::detail::member_t<decltype(Value)>::owner;
        detail::move_value_of(instance, element, detail::group_of<group>(), reflection::detail::offset_of<Value>(),
                              &value, how, detail::NONE_BACK);
    }

    // there and back in how.time, so many times; 0: until it is set, animated or reset. The value stays what it is
    template <auto Value>
        requires(detail::MOVES<typename reflection::detail::member_t<decltype(Value)>::type>)
    void pulse(instance_t instance, const name_t& element,
               const typename reflection::detail::member_t<decltype(Value)>::type& value, const motion_t& how = {},
               u32 times = 1)
    {
        using group = typename reflection::detail::member_t<decltype(Value)>::owner;
        detail::move_value_of(instance, element, detail::group_of<group>(), reflection::detail::offset_of<Value>(),
                              &value, how, times);
    }

    // where it was last drawn, in the output's pixels, without effects; empty: not shown
    TAU_ENGINE_API rect_t rect_of(instance_t instance, const name_t& element);
} // namespace tau::ui
