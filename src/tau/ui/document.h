#pragma once

#include "tau/asset.h"
#include "tau/assets/data.h"
#include "tau/defines.h"
#include "tau/entity.h"
#include "tau/hash.h"
#include "tau/math.h"
#include "tau/reflection.h"
#include "tau/ui/draw_list.h"
#include "tau/ui/text.h"

#include <fmt/format.h>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tau
{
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

    // a style's four groups: each knows which of its values are set (reflection's partial structs), the others come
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

    struct style_t
    {
        layout_style_t layout;
        box_style_t box;
        text_style_t text;
        effect_style_t effect;
    };

    struct content_t
    {
        reflection::set_fields_t set;
        std::string text;
        asset_t<texture_t> image;
        // 0 .. 1
        f32 value = 0.0f;
        // off: it takes no room either
        bool visible = true;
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
    };

    struct ui_document_t
    {
        // its lengths are pixels of an output this large; another output scales them all, by the side that fits less
        vec2 reference = {1920.0f, 1080.0f};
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
    };

    // shown until close() or the end of Play, higher layers over lower ones. Seen once all it needs has loaded
    TAU_ENGINE_API instance_t open(data_ref_t<ui_document_t> document, i32 layer = 0);
    TAU_ENGINE_API instance_t open(std::string_view path, i32 layer = 0);
    TAU_ENGINE_API void close(instance_t instance);
    // what an entity's ui_screen_t shows in Play; none without one
    TAU_ENGINE_API instance_t instance_of(entity_ref_t screen);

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
    TAU_ENGINE_API void reset(instance_t instance, const name_t& element);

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

    namespace detail
    {
        enum class group_e : u8
        {
            LAYOUT,
            BOX,
            TEXT,
            EFFECT,
        };

        template <typename G>
        constexpr group_e group_of()
        {
            if constexpr (std::is_same_v<G, layout_style_t>) { return group_e::LAYOUT; }
            else if constexpr (std::is_same_v<G, box_style_t>) { return group_e::BOX; }
            else if constexpr (std::is_same_v<G, text_style_t>) { return group_e::TEXT; }
            else
            {
                static_assert(std::is_same_v<G, effect_style_t>, "a value of a style's group: &ui::box_style_t::color");
                return group_e::EFFECT;
            }
        }

        TAU_ENGINE_API void set_value_of(instance_t instance, const name_t& element, group_e group, u32 offset,
                                         const void* value);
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

    // where it was last drawn, in the output's pixels, without effects; empty: not shown
    TAU_ENGINE_API rect_t rect_of(instance_t instance, const name_t& element);
} // namespace tau::ui
