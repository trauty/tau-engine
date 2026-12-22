#include "tau/ui/text.h"

#include "tau/assets/font.h"
#include "tau/ui/utf8.h"

#include <algorithm>
#include <cmath>

namespace tau::ui
{
    namespace
    {
        constexpr u32 ELLIPSIS = 0x2026;
        constexpr f32 TAB_SPACES = 4.0f;
        // a line may be wider by rounding: measured, then laid out at that width
        constexpr f32 SLACK = 0.01f;

        bool is_space(u32 c)
        { return c == ' ' || c == '\t' || c == 0x3000 || (c >= 0x2000 && c <= 0x200b && c != 0x2007); }
        bool breaks_after(u32 c) { return c == '-' || c == 0x2010 || c == 0x2013 || c == 0x2014; }

        struct layouter_t
        {
            const font_t& font;
            const text_format_t& format;
            text_layout_t& out;

            // the open line: its first glyph, the pen, the end of its last visible glyph
            u32 first = 0;
            f32 pen = 0.0f;
            f32 end = 0.0f;
            const font_glyph_t* previous = nullptr;

            // where it may wrap: the next line's first glyph, this one's end there, the pen there
            bool can_wrap = false;
            u32 wrap_glyph = 0;
            f32 wrap_end = 0.0f;
            f32 wrap_pen = 0.0f;

            u32 glyph_count() const { return static_cast<u32>(out.glyphs.size()); }

            f32 advance_of(const font_glyph_t& g, bool digit) const
            {
                const f32 em = digit && format.fixed_digits ? font.digit_advance : g.advance;
                return (em + format.letter_spacing) * format.size;
            }

            void allow_wrap()
            {
                can_wrap = true;
                wrap_glyph = glyph_count();
                wrap_end = end;
                wrap_pen = pen;
            }

            void close(u32 last_glyph, f32 width)
            {
                out.lines.push_back({.first_glyph = first, .glyph_count = last_glyph - first, .width = width});
                first = last_glyph;
                can_wrap = false;
            }

            void new_line()
            {
                close(glyph_count(), end);
                pen = end = 0.0f;
                previous = nullptr;
            }

            // the glyphs past the last chance to wrap go to the next line; none: the word is cut here
            void wrap()
            {
                if (!can_wrap)
                {
                    new_line();
                    return;
                }
                const f32 shift = wrap_pen;
                close(wrap_glyph, wrap_end);
                for (u32 i = first; i < glyph_count(); i++) { out.glyphs[i].x -= shift; }
                pen -= shift;
                end = std::max(end - shift, 0.0f);
            }

            bool last_line() const { return format.max_lines > 0 && out.lines.size() + 1 >= format.max_lines; }

            void end_with_ellipsis()
            {
                u32 glyph = font.glyph_of(ELLIPSIS);
                const u32 dots = glyph != 0 ? 1 : 3;
                if (glyph == 0) { glyph = font.glyph_of('.'); }
                const f32 step = advance_of(font.glyphs[glyph], false);

                while (format.width > 0.0f && glyph_count() > first && end + step * f32(dots) > format.width + SLACK)
                {
                    end = out.glyphs.back().x;
                    out.glyphs.pop_back();
                }
                for (u32 i = 0; i < dots; i++, end += step) { out.glyphs.push_back({.glyph = glyph, .x = end}); }
                close(glyph_count(), end);
            }

            // false: the text ends here
            bool add(u32 c, bool more)
            {
                if (c == '\n')
                {
                    if (last_line() && more)
                    {
                        end_with_ellipsis();
                        return false;
                    }
                    new_line();
                    return true;
                }
                if (c < 0x20 && c != '\t') { return true; }

                const u32 index = font.glyph_of(c == '\t' ? ' ' : c);
                const font_glyph_t& glyph = font.glyphs[index];
                const bool digit = c >= '0' && c <= '9';
                if (is_space(c))
                {
                    pen += c == 0x200b ? 0.0f : advance_of(glyph, false) * (c == '\t' ? TAB_SPACES : 1.0f);
                    previous = nullptr;
                    allow_wrap();
                    return true;
                }

                const bool fixed = digit && format.fixed_digits;
                const auto kern = [&]
                { return previous && !fixed ? font.kerning(*previous, glyph) * format.size : 0.0f; };
                const f32 advance = advance_of(glyph, digit);
                const f32 visible = advance - format.letter_spacing * format.size;
                if (format.width > 0.0f && glyph_count() > first && pen + kern() + visible > format.width + SLACK)
                {
                    if (last_line())
                    {
                        end_with_ellipsis();
                        return false;
                    }
                    wrap();
                    // the word itself is wider than a line
                    if (glyph_count() > first && pen + kern() + visible > format.width + SLACK) { new_line(); }
                }

                pen += kern();
                const f32 centred = fixed ? (font.digit_advance - glyph.advance) * 0.5f * format.size : 0.0f;
                out.glyphs.push_back({.glyph = index, .x = pen + centred});
                end = pen + visible;
                pen += advance;
                previous = fixed ? nullptr : &glyph;
                if (breaks_after(c)) { allow_wrap(); }
                return true;
            }
        };
    } // namespace

    void layout_text(const font_t& font, std::string_view text, const text_format_t& format, text_layout_t& out)
    {
        out.size = format.size;
        out.glyphs.clear();
        out.lines.clear();

        layouter_t layouter{.font = font, .format = format, .out = out};
        bool open = true;
        while (open && !text.empty())
        {
            const u32 c = next_codepoint(text);
            open = layouter.add(c, !text.empty());
        }
        if (open) { layouter.new_line(); }

        f32 widest = 0.0f;
        for (const text_line_t& line : out.lines) { widest = std::max(widest, line.width); }

        // baselines and line starts on whole pixels
        const f32 height = font.line_height * format.size * format.line_spacing;
        const f32 top = (height - (font.descent - font.ascent) * format.size) * 0.5f - font.ascent * format.size;
        const f32 room = format.width > 0.0f ? format.width : widest;
        const f32 share = format.align == text_align_e::LEFT     ? 0.0f
                          : format.align == text_align_e::CENTER ? 0.5f
                                                                 : 1.0f;
        for (size_t i = 0; i < out.lines.size(); i++)
        {
            text_line_t& line = out.lines[i];
            line.x = std::round((room - line.width) * share);
            line.baseline = std::round(top + height * static_cast<f32>(i));
            for (u32 g = line.first_glyph; g < line.first_glyph + line.glyph_count; g++)
            {
                out.glyphs[g].x += line.x;
                out.glyphs[g].y = line.baseline;
            }
        }
        out.extent = {widest, height * static_cast<f32>(out.lines.size())};
    }
} // namespace tau::ui
