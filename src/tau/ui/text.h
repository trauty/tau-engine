#pragma once

#include "tau/defines.h"
#include "tau/math.h"

#include <string_view>
#include <vector>

namespace tau { struct font_t; }

namespace tau::ui
{
    enum class text_align_e : u8
    {
        LEFT,
        CENTER,
        RIGHT,
    };

    struct text_format_t
    {
        // pixels per em
        f32 size = 16.0f;
        // wrapped at and aligned in; 0: not wrapped, aligned in the widest line
        f32 width = 0.0f;
        text_align_e align = text_align_e::LEFT;
        // x the font's
        f32 line_spacing = 1.0f;
        // em
        f32 letter_spacing = 0.0f;
        // what is left out becomes an ellipsis; 0: any number
        u32 max_lines = 0;
        // every digit as wide as the widest: a running number stands still
        bool fixed_digits = false;
    };

    // its pen position, pixels from the text's left top corner, +y down
    struct placed_glyph_t
    {
        u32 glyph = 0;
        f32 x = 0.0f;
        f32 y = 0.0f;
    };

    struct text_line_t
    {
        u32 first_glyph = 0;
        u32 glyph_count = 0;
        f32 x = 0.0f;
        f32 baseline = 0.0f;
        f32 width = 0.0f;
    };

    struct text_layout_t
    {
        f32 size = 0.0f;
        // the widest line, every line's height
        vec2 extent;
        std::vector<placed_glyph_t> glyphs;
        std::vector<text_line_t> lines;
    };

    // UTF-8, lines end at '\n' and wrap after spaces and dashes; out keeps its capacity
    TAU_ENGINE_API void layout_text(const font_t& font, std::string_view text, const text_format_t& format,
                                    text_layout_t& out);
} // namespace tau::ui
