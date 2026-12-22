#pragma once

#include "tau/asset.h"
#include "tau/assets/font_format.h"
#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/static_image.h"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tau
{
    // Latin, Inter Regular and SemiBold
    inline constexpr const char* DEFAULT_FONT_PATH = "engine://assets/fonts/inter.ttf";
    inline constexpr const char* DEFAULT_BOLD_FONT_PATH = "engine://assets/fonts/inter_semibold.ttf";

    // a .ttf or .otf as distance fields: sharp at any size
    struct TAU_ENGINE_API font_t
    {
        static constexpr std::string_view type_key = "font";

        // em units (x size: pixels), +y down from the baseline: ascent < 0 < descent
        f32 ascent = 0.0f;
        f32 descent = 0.0f;
        f32 line_height = 0.0f;
        // of a flat capital, of a flat small letter
        f32 cap_height = 0.0f;
        f32 x_height = 0.0f;
        // the widest digit
        f32 digit_advance = 0.0f;
        f32 texels_per_em = 0.0f;
        f32 range = 0.0f;

        // the first is drawn for characters the font lacks
        std::vector<font_glyph_t> glyphs;
        renderer::static_image::image_t atlas;
        u32 atlas_width = 0;
        u32 atlas_height = 0;

        // 0: not in the font
        u32 glyph_of(u32 codepoint) const
        {
            const u32 page = codepoint / TAU_FONT_PAGE;
            return page < pages.size() ? characters[size_t(pages[page]) * TAU_FONT_PAGE + codepoint % TAU_FONT_PAGE]
                                       : 0;
        }

        // em, added to the left one's advance
        f32 kerning(const font_glyph_t& left, const font_glyph_t& right) const
        { return kerns.empty() ? 0.0f : kerns[size_t(left.kern_row) * kern_columns + right.kern_column]; }

        // how far an outline or a shadow's blur reaches at a text size, pixels
        f32 reach(f32 size) const { return range * 0.5f / texels_per_em * size; }

        // per page its place in characters, the first an empty one
        std::vector<u16> pages;
        std::vector<u16> characters;
        std::vector<f32> kerns;
        u32 kern_columns = 0;
    };

    template <>
    struct TAU_ENGINE_API asset_loader_t<font_t>
    {
        static std::optional<font_t> load(const std::string& path, std::span<const u8> bytes);
        static void unload(font_t& font);
    };
} // namespace tau
