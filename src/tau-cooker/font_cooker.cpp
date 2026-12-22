#include "font_cooker.h"

#include "tau-cooker/font_kerning.h"
#include "tau/assets/font_format.h"
#include "tau/bytes.h"
#include "tau/log.h"
#include "tau/os.h"
#include "tau/ui/utf8.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <core/ShapeDistanceFinder.h>
#include <map>
#include <msdfgen.h>
#include <optional>
#include <span>
#include <stb_truetype.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tau::cooker::font
{
    namespace
    {
        struct range_t
        {
            u32 first;
            u32 last;
        };

        // letters to Latin Extended-A, dashes, quotes, bullets, ellipsis, per mille, angle quotes, fraction slash,
        // superscripts, currencies, numero, trade mark, arrows, minus and comparison signs
        constexpr range_t LATIN[] = {
            {0x20,   0x7e  },
            {0xa0,   0x17f },
            {0x218,  0x21b },
            {0x2010, 0x2027},
            {0x2030, 0x203a},
            {0x2044, 0x2044},
            {0x2070, 0x2089},
            {0x20a0, 0x20bf},
            {0x2116, 0x2122},
            {0x2190, 0x2199},
            {0x2212, 0x2212},
            {0x221e, 0x221e},
            {0x2248, 0x2248},
            {0x2260, 0x2265},
            {0xfffd, 0xfffd},
        };
        constexpr range_t GREEK[] = {
            {0x370, 0x3ff}
        };
        constexpr range_t CYRILLIC[] = {
            {0x400, 0x52f}
        };
        constexpr range_t EVERYTHING[] = {
            {0x20, 0x10ffff}
        };

        // stb_truetype trusts the file: at least its tables lie inside it
        bool tables_inside(std::span<const u8> file)
        {
            const auto u32_at = [&](size_t at)
            { return u32(file[at]) << 24 | u32(file[at + 1]) << 16 | u32(file[at + 2]) << 8 | u32(file[at + 3]); };
            if (file.size() < 12) { return false; }
            const size_t tables = size_t(file[4]) << 8 | file[5];
            if (file.size() < 12 + tables * 16) { return false; }
            for (size_t i = 0; i < tables; i++)
            {
                const u64 offset = u32_at(12 + i * 16 + 8);
                const u64 length = u32_at(12 + i * 16 + 12);
                if (offset + length > file.size()) { return false; }
            }
            return true;
        }

        // the font's glyph indices, ours their order, and the characters drawn with them; the first is .notdef
        struct selection_t
        {
            std::vector<i32> glyphs = {0};
            std::map<u32, u16> characters;
        };

        std::optional<selection_t> select_glyphs(const stbtt_fontinfo& info, const font_import_t& settings,
                                                 const std::string& path)
        {
            selection_t out;
            std::unordered_map<i32, u16> known;
            bool fits = true;
            const auto add = [&](u32 codepoint)
            {
                const i32 glyph = stbtt_FindGlyphIndex(&info, static_cast<i32>(codepoint));
                if (glyph == 0) { return false; }
                fits = fits && out.glyphs.size() < UINT16_MAX;
                if (!fits) { return true; }
                const auto [it, added] = known.try_emplace(glyph, static_cast<u16>(out.glyphs.size()));
                if (added) { out.glyphs.push_back(glyph); }
                out.characters[codepoint] = it->second;
                return true;
            };
            const auto add_ranges = [&](std::span<const range_t> ranges)
            {
                for (const range_t& r : ranges)
                {
                    for (u32 c = r.first; c <= r.last; c++) { add(c); }
                }
            };
            if (settings.all) { add_ranges(EVERYTHING); }
            if (settings.latin) { add_ranges(LATIN); }
            if (settings.greek) { add_ranges(GREEK); }
            if (settings.cyrillic) { add_ranges(CYRILLIC); }

            std::string missing;
            for (std::string_view rest = settings.extra; !rest.empty();)
            {
                const std::string_view before = rest;
                const u32 codepoint = ui::next_codepoint(rest);
                if (codepoint > 0x20 && !add(codepoint)) { missing += before.substr(0, before.size() - rest.size()); }
            }
            if (!missing.empty()) { TAU_LOG_WARN("FONT", "{} has none of: {}", path, missing); }
            if (!fits)
            {
                TAU_LOG_ERROR("FONT", "{} has more than {} glyphs", path, UINT16_MAX);
                return std::nullopt;
            }
            if (out.characters.empty())
            {
                TAU_LOG_ERROR("FONT", "{} has none of the characters its import settings ask for", path);
                return std::nullopt;
            }
            return out;
        }

        msdfgen::Shape outline_of(const stbtt_fontinfo& info, i32 glyph)
        {
            stbtt_vertex* vertices = nullptr;
            const i32 count = stbtt_GetGlyphShape(&info, glyph, &vertices);

            using msdfgen::Point2;
            msdfgen::Shape shape;
            msdfgen::Contour* contour = nullptr;
            Point2 at;
            for (i32 i = 0; i < count; i++)
            {
                const stbtt_vertex& v = vertices[i];
                const Point2 to(v.x, v.y);
                switch (v.type)
                {
                case STBTT_vmove: contour = &shape.addContour(); break;
                case STBTT_vline:
                    if (contour && to != at) { contour->addEdge(msdfgen::EdgeHolder(at, to)); }
                    break;
                case STBTT_vcurve:
                    if (contour) { contour->addEdge(msdfgen::EdgeHolder(at, Point2(v.cx, v.cy), to)); }
                    break;
                case STBTT_vcubic:
                    if (contour)
                    {
                        contour->addEdge(msdfgen::EdgeHolder(at, Point2(v.cx, v.cy), Point2(v.cx1, v.cy1), to));
                    }
                    break;
                default: break;
                }
                at = to;
            }
            stbtt_FreeShape(&info, vertices);
            std::erase_if(shape.contours, [](const msdfgen::Contour& c) { return c.edges.empty(); });
            return shape;
        }

        struct glyph_image_t
        {
            u32 width = 0;
            u32 height = 0;
            // the box's left bottom corner, texels from the pen on the baseline, +y up
            i32 left = 0;
            i32 bottom = 0;
            // RGBA8, the top row first
            std::vector<u8> texels;
        };

        glyph_image_t draw_glyph(const stbtt_fontinfo& info, i32 glyph, f64 texels_per_unit, f64 range)
        {
            glyph_image_t out;
            msdfgen::Shape shape = outline_of(info, glyph);
            if (shape.contours.empty()) { return out; }

            shape.normalize();
            const msdfgen::Shape::Bounds bounds = shape.getBounds();
            // TrueType and PostScript wind the other way round: outside is negative
            const msdfgen::Point2 outside(bounds.l - (bounds.r - bounds.l) - 1.0,
                                          bounds.b - (bounds.t - bounds.b) - 1.0);
            if (msdfgen::SimpleTrueShapeDistanceFinder::oneShotDistance(shape, outside) > 0.0)
            {
                for (msdfgen::Contour& contour : shape.contours) { contour.reverse(); }
            }
            msdfgen::edgeColoringSimple(shape, 3.0);

            // half the range around the outline, half a texel more: the quad's corners are texel centres
            const f64 border = range * 0.5 + 0.5;
            out.left = static_cast<i32>(std::floor(bounds.l * texels_per_unit - border));
            out.bottom = static_cast<i32>(std::floor(bounds.b * texels_per_unit - border));
            out.width = static_cast<u32>(static_cast<i32>(std::ceil(bounds.r * texels_per_unit + border)) - out.left);
            out.height =
                static_cast<u32>(static_cast<i32>(std::ceil(bounds.t * texels_per_unit + border)) - out.bottom);

            const msdfgen::Projection projection(
                msdfgen::Vector2(texels_per_unit),
                msdfgen::Vector2(-out.left / texels_per_unit, -out.bottom / texels_per_unit));
            const msdfgen::SDFTransformation transformation(projection, msdfgen::Range(range / texels_per_unit));
            msdfgen::Bitmap<f32, 4> field(static_cast<i32>(out.width), static_cast<i32>(out.height));
            msdfgen::generateMTSDF(field, shape, transformation);

            out.texels.resize(size_t(out.width) * out.height * 4);
            for (u32 y = 0; y < out.height; y++)
            {
                const f32* row = field(0, static_cast<i32>(out.height - 1 - y));
                u8* to = out.texels.data() + size_t(y) * out.width * 4;
                for (u32 i = 0; i < out.width * 4; i++) { to[i] = msdfgen::pixelFloatToByte(row[i]); }
            }
            return out;
        }

        struct atlas_t
        {
            u32 width = 0;
            u32 height = 0;
            // per glyph its left top corner
            std::vector<std::pair<u32, u32>> places;
        };

        // rows of falling height, no gap needed: a quad ends at its box's outermost texel centres
        std::optional<atlas_t> pack(std::span<const glyph_image_t> images)
        {
            std::vector<u32> order(images.size());
            for (u32 i = 0; i < order.size(); i++) { order[i] = i; }
            std::ranges::stable_sort(order, std::greater{}, [&](u32 i) { return images[i].height; });

            for (u32 width = 128; width <= TAU_FONT_MAX_ATLAS; width *= 2)
            {
                atlas_t out = {.width = width, .places = std::vector<std::pair<u32, u32>>(images.size())};
                u32 x = 0, y = 0, row = 0;
                bool ok = true;
                for (const u32 i : order)
                {
                    const glyph_image_t& image = images[i];
                    ok = ok && image.width <= width;
                    if (x + image.width > width)
                    {
                        y += row;
                        x = 0;
                        row = 0;
                    }
                    out.places[i] = {x, y};
                    x += image.width;
                    row = std::max(row, image.height);
                }
                out.height = std::max(y + row, 1u);
                if (ok && out.height <= width) { return out; }
            }
            return std::nullopt;
        }

        // equal rows and equal columns of the pairs' table once
        struct kerning_t
        {
            std::vector<u16> row_of;
            std::vector<u16> column_of;
            u32 rows = 0;
            u32 columns = 0;
            std::vector<i16> units;
        };

        kerning_t kerning_of(const stbtt_fontinfo& info, std::span<const u8> file, std::span<const i32> glyphs)
        {
            const size_t count = glyphs.size();
            kerning_t out = {.row_of = std::vector<u16>(count), .column_of = std::vector<u16>(count)};
            const pair_kerning_t pairs(file, static_cast<u32>(info.gpos));
            // the old kern table where there is no GPOS kerning
            stbtt_fontinfo old = info;
            old.gpos = 0;
            if ((info.gpos == 0 || pairs.empty()) && old.kern == 0) { return out; }
            std::vector<u16> rights(glyphs.begin(), glyphs.end());

            std::map<std::vector<i16>, u16> rows;
            std::vector<const std::vector<i16>*> row_values;
            for (size_t left = 0; left < count; left++)
            {
                std::vector<i16> row(count);
                if (info.gpos != 0 && !pairs.empty()) { row = pairs.row(rights[left], rights); }
                else
                {
                    for (size_t right = 0; right < count; right++)
                    {
                        row[right] = static_cast<i16>(stbtt_GetGlyphKernAdvance(&old, glyphs[left], glyphs[right]));
                    }
                }
                const auto [it, added] = rows.try_emplace(std::move(row), static_cast<u16>(rows.size()));
                if (added) { row_values.push_back(&it->first); }
                out.row_of[left] = it->second;
            }

            std::map<std::vector<i16>, u16> columns;
            std::vector<const std::vector<i16>*> column_values;
            for (size_t right = 0; right < count; right++)
            {
                std::vector<i16> column(row_values.size());
                for (size_t r = 0; r < row_values.size(); r++) { column[r] = (*row_values[r])[right]; }
                const auto [it, added] = columns.try_emplace(std::move(column), static_cast<u16>(columns.size()));
                if (added) { column_values.push_back(&it->first); }
                out.column_of[right] = it->second;
            }

            // one row and one column: no pair kerned
            if (row_values.size() == 1 && column_values.size() == 1 && (*row_values[0])[0] == 0) { return out; }
            out.rows = static_cast<u32>(row_values.size());
            out.columns = static_cast<u32>(column_values.size());
            for (u32 r = 0; r < out.rows; r++)
            {
                for (u32 c = 0; c < out.columns; c++) { out.units.push_back((*column_values[c])[r]); }
            }
            return out;
        }

        // the top of a flat letter, em
        f32 height_of(const stbtt_fontinfo& info, u32 codepoint, f32 em_per_unit, f32 fallback)
        {
            i32 x0 = 0, y0 = 0, x1 = 0, y1 = 0;
            const i32 glyph = stbtt_FindGlyphIndex(&info, static_cast<i32>(codepoint));
            if (glyph == 0 || !stbtt_GetGlyphBox(&info, glyph, &x0, &y0, &x1, &y1)) { return fallback; }
            return static_cast<f32>(y1) * em_per_unit;
        }
    } // namespace

    bool cook_font(const std::string& input_path, const std::string& output_path, const font_import_t& settings,
                   u32 threads)
    {
        const std::optional<std::string> file = os::read_file(input_path);
        if (!file)
        {
            TAU_LOG_ERROR("FONT", "Could not read {}", input_path);
            return false;
        }
        const u8* bytes = reinterpret_cast<const u8*>(file->data());
        stbtt_fontinfo info;
        if (!tables_inside({bytes, file->size()}) || !stbtt_InitFont(&info, bytes, 0))
        {
            TAU_LOG_ERROR("FONT", "{} is no font", input_path);
            return false;
        }

        const std::optional<selection_t> selection = select_glyphs(info, settings, input_path);
        if (!selection) { return false; }
        const std::vector<i32>& glyphs = selection->glyphs;

        const f32 em_per_unit = stbtt_ScaleForMappingEmToPixels(&info, 1.0f);
        const f64 glyph_size = std::clamp(settings.glyph_size, 16u, 256u);
        const f64 range = std::clamp(settings.range, 2.0f, 64.0f);

        std::vector<glyph_image_t> images(glyphs.size());
        std::atomic<size_t> next{0};
        const auto work = [&]
        {
            for (size_t i = next++; i < images.size(); i = next++)
            {
                images[i] = draw_glyph(info, glyphs[i], glyph_size * em_per_unit, range);
            }
        };
        std::vector<std::thread> workers;
        const u32 count = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());
        for (u32 i = 1; i < count; i++) { workers.emplace_back(work); }
        work();
        for (std::thread& worker : workers) { worker.join(); }

        const std::optional<atlas_t> atlas = pack(images);
        if (!atlas)
        {
            TAU_LOG_ERROR("FONT",
                          "{}: {} glyphs at {} pixels do not fit {} x {}, take a smaller glyph size or fewer "
                          "characters",
                          input_path, glyphs.size(), glyph_size, TAU_FONT_MAX_ATLAS, TAU_FONT_MAX_ATLAS);
            return false;
        }
        const kerning_t kerning = kerning_of(info, {bytes, file->size()}, glyphs);

        std::vector<u16> page_numbers;
        std::vector<u16> pages;
        for (const auto& [codepoint, glyph] : selection->characters)
        {
            const u16 page = static_cast<u16>(codepoint / TAU_FONT_PAGE);
            if (page_numbers.empty() || page_numbers.back() != page)
            {
                page_numbers.push_back(page);
                pages.resize(pages.size() + TAU_FONT_PAGE);
            }
            pages[pages.size() - TAU_FONT_PAGE + codepoint % TAU_FONT_PAGE] = glyph;
        }

        i32 ascent = 0, descent = 0, line_gap = 0;
        stbtt_GetFontVMetrics(&info, &ascent, &descent, &line_gap);

        font_header_t header;
        header.ascent = static_cast<f32>(-ascent) * em_per_unit;
        header.descent = static_cast<f32>(-descent) * em_per_unit;
        header.line_height = static_cast<f32>(ascent - descent + line_gap) * em_per_unit;
        header.cap_height = height_of(info, 'H', em_per_unit, -header.ascent * 0.75f);
        header.x_height = height_of(info, 'x', em_per_unit, header.cap_height * 0.75f);
        header.texels_per_em = static_cast<f32>(glyph_size);
        header.range = static_cast<f32>(range);
        header.em_per_unit = em_per_unit;
        header.glyph_count = static_cast<u32>(glyphs.size());
        header.page_count = static_cast<u32>(page_numbers.size());
        header.kern_rows = kerning.rows;
        header.kern_columns = kerning.columns;
        header.atlas_width = atlas->width;
        header.atlas_height = atlas->height;

        std::vector<font_glyph_t> records(glyphs.size());
        std::vector<u8> texels(size_t(atlas->width) * atlas->height * 4);
        for (size_t i = 0; i < glyphs.size(); i++)
        {
            font_glyph_t& r = records[i];
            i32 advance = 0, bearing = 0;
            stbtt_GetGlyphHMetrics(&info, glyphs[i], &advance, &bearing);
            r.advance = static_cast<f32>(advance) * em_per_unit;
            r.kern_row = kerning.row_of[i];
            r.kern_column = kerning.column_of[i];

            const glyph_image_t& image = images[i];
            if (image.texels.empty()) { continue; }
            const auto [x, y] = atlas->places[i];
            for (u32 row = 0; row < image.height; row++)
            {
                std::copy_n(image.texels.data() + size_t(row) * image.width * 4, size_t(image.width) * 4,
                            texels.data() + (size_t(y + row) * atlas->width + x) * 4);
            }
            // from the outermost texels' centres
            const f32 em = 1.0f / header.texels_per_em;
            r.min_x = (static_cast<f32>(image.left) + 0.5f) * em;
            r.max_x = (static_cast<f32>(image.left + static_cast<i32>(image.width)) - 0.5f) * em;
            r.min_y = -(static_cast<f32>(image.bottom + static_cast<i32>(image.height)) - 0.5f) * em;
            r.max_y = -(static_cast<f32>(image.bottom) + 0.5f) * em;
            r.u0 = static_cast<u16>(x * 2 + 1);
            r.v0 = static_cast<u16>(y * 2 + 1);
            r.u1 = static_cast<u16>((x + image.width) * 2 - 1);
            r.v1 = static_cast<u16>((y + image.height) * 2 - 1);
        }

        byte_writer_t out;
        out.write(header);
        out.array(records);
        out.array(page_numbers);
        out.array(pages);
        out.array(kerning.units);
        out.array(texels);
        TAU_LOG_INFO("FONT", "{}: {} glyphs, {} x {} atlas, {} x {} kerning classes, {:.1f} MB", input_path,
                     glyphs.size(), atlas->width, atlas->height, kerning.rows, kerning.columns,
                     static_cast<f64>(out.data.size()) / (1024.0 * 1024.0));
        return os::write_file_atomic(output_path, out.data);
    }
} // namespace tau::cooker::font
