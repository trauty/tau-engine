#pragma once

#include "tau/defines.h"

namespace tau
{
    constexpr u32 TAU_FONT_MAGIC = 0x544e4654; // "TFNT"
    constexpr u32 TAU_FONT_VERSION = 1;
    constexpr u32 TAU_FONT_MAX_ATLAS = 4096;
    // codepoints per page of the character map, pages up to U+10FFFF
    constexpr u32 TAU_FONT_PAGE = 256;
    constexpr u32 TAU_FONT_PAGES = 0x110000 / TAU_FONT_PAGE;

    // em units (x size: pixels), +y down from the baseline, the pen at x 0
    struct font_glyph_t
    {
        f32 advance = 0.0f;
        // the quad the distance field covers, empty: nothing drawn
        f32 min_x = 0.0f, min_y = 0.0f;
        f32 max_x = 0.0f, max_y = 0.0f;
        // its corners in the atlas, half texels
        u16 u0 = 0, v0 = 0;
        u16 u1 = 0, v1 = 0;
        // into the kerning matrix, as the left and the right one of a pair
        u16 kern_row = 0;
        u16 kern_column = 0;
    };

    // then glyphs (the first is drawn for characters the font lacks), page_count pages of glyph indices with their
    // page numbers ahead (u16 each), kern_rows x kern_columns i16 font units, the atlas (RGBA8, atlas_width x
    // atlas_height: the multi-channel distance, the true one in alpha)
    struct font_header_t
    {
        u32 magic = TAU_FONT_MAGIC;
        u32 version = TAU_FONT_VERSION;
        // em units, +y down: ascent < 0 < descent
        f32 ascent = 0.0f;
        f32 descent = 0.0f;
        f32 line_height = 0.0f;
        f32 cap_height = 0.0f;
        f32 x_height = 0.0f;
        // atlas texels per em, and the distance from 0 to 1 in texels
        f32 texels_per_em = 0.0f;
        f32 range = 0.0f;
        f32 em_per_unit = 0.0f;
        u32 glyph_count = 0;
        u32 page_count = 0;
        u32 kern_rows = 0;
        u32 kern_columns = 0;
        u32 atlas_width = 0;
        u32 atlas_height = 0;
    };
} // namespace tau
