#include "tau/assets/font.h"

#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/rhi/device.h"

#include <algorithm>

namespace tau
{
    namespace
    {
        // every index a lookup follows without a check of its own
        bool read_tables(byte_reader_t& in, const font_header_t& header, font_t& font)
        {
            font.glyphs = in.array<font_glyph_t>(header.glyph_count);
            const std::vector<u16> numbers = in.array<u16>(header.page_count);
            const std::vector<u16> characters = in.array<u16>(u64(header.page_count) * TAU_FONT_PAGE);
            const std::vector<i16> kerns = in.array<i16>(u64(header.kern_rows) * header.kern_columns);
            if (!in.ok || font.glyphs.empty()) { return false; }

            const u32 count = header.glyph_count;
            if (std::ranges::any_of(characters, [count](u16 glyph) { return glyph >= count; })) { return false; }
            const auto kern_ok = [&header](const font_glyph_t& g)
            { return g.kern_row < header.kern_rows && g.kern_column < header.kern_columns; };
            if (!kerns.empty() && !std::ranges::all_of(font.glyphs, kern_ok)) { return false; }

            u32 last = 0;
            for (const u16 number : numbers)
            {
                if (number >= TAU_FONT_PAGES) { return false; }
                last = std::max<u32>(last, number);
            }
            font.pages.assign(numbers.empty() ? 0 : last + 1, 0);
            font.characters.assign(TAU_FONT_PAGE, 0);
            font.characters.insert(font.characters.end(), characters.begin(), characters.end());
            for (size_t i = 0; i < numbers.size(); i++) { font.pages[numbers[i]] = static_cast<u16>(i + 1); }

            font.kern_columns = header.kern_columns;
            font.kerns.reserve(kerns.size());
            for (const i16 units : kerns) { font.kerns.push_back(static_cast<f32>(units) * header.em_per_unit); }
            return true;
        }
    } // namespace

    std::optional<font_t> asset_loader_t<font_t>::load(const std::string& path, std::span<const u8> bytes)
    {
        byte_reader_t in{bytes};
        const font_header_t header = in.read<font_header_t>();
        if (!in.ok || header.magic != TAU_FONT_MAGIC || header.version != TAU_FONT_VERSION)
        {
            TAU_LOG_ERROR("FONT", "Missing, invalid or outdated font, recook: {}", path);
            return std::nullopt;
        }

        font_t font;
        font.ascent = header.ascent;
        font.descent = header.descent;
        font.line_height = header.line_height;
        font.cap_height = header.cap_height;
        font.x_height = header.x_height;
        font.texels_per_em = header.texels_per_em;
        font.range = header.range;
        font.atlas_width = header.atlas_width;
        font.atlas_height = header.atlas_height;

        const bool sizes_ok = header.atlas_width > 0 && header.atlas_width <= TAU_FONT_MAX_ATLAS &&
                              header.atlas_height > 0 && header.atlas_height <= TAU_FONT_MAX_ATLAS &&
                              header.texels_per_em > 0.0f && header.range > 0.0f &&
                              header.kern_rows <= header.glyph_count && header.kern_columns <= header.glyph_count;
        if (!sizes_ok || !read_tables(in, header, font))
        {
            TAU_LOG_ERROR("FONT", "Damaged font: {}", path);
            return std::nullopt;
        }
        for (u32 digit = '0'; digit <= '9'; digit++)
        {
            font.digit_advance = std::max(font.digit_advance, font.glyphs[font.glyph_of(digit)].advance);
        }

        const std::span<const u8> texels = in.view(u64(header.atlas_width) * header.atlas_height * 4);
        if (!in.ok)
        {
            TAU_LOG_ERROR("FONT", "Damaged font: {}", path);
            return std::nullopt;
        }
        font.atlas = renderer::static_image::create(
            {
                .name = path.c_str(),
                .category = renderer::device::memory_category::TEXTURES,
                .group = "fonts",
                .format = VK_FORMAT_R8G8B8A8_UNORM,
                .extent = {header.atlas_width, header.atlas_height, 1}
        },
            texels);
        if (!font.atlas.valid())
        {
            TAU_LOG_ERROR("FONT", "{}: not uploaded", path);
            return std::nullopt;
        }
        return font;
    }

    void asset_loader_t<font_t>::unload(font_t& font) { renderer::static_image::destroy(font.atlas); }
} // namespace tau
