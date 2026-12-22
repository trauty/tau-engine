#include "tau/ui/draw_list.h"

#include "tau/assets/font.h"
#include "tau/assets/texture.h"
#include "tau/ui/text.h"

#include <cmath>

namespace tau::ui
{
    namespace
    {
        u32 unorm16x2(vec2 v)
        {
            const auto unorm = [](f32 x) { return static_cast<u32>(std::clamp(x, 0.0f, 1.0f) * 65535.0f + 0.5f); };
            return unorm(v.x) | unorm(v.y) << 16;
        }

        // 1/8 pixels
        u32 radii2(f32 a, f32 b)
        {
            const auto fixed = [](f32 x) { return static_cast<u32>(std::clamp(x * 8.0f + 0.5f, 0.0f, 65535.0f)); };
            return fixed(a) | fixed(b) << 16;
        }
    } // namespace

    void draw_list_t::clear()
    {
        quads.clear();
        states.assign(1, state_t{});
        current = 0;
    }

    u32 draw_list_t::add_state(const state_t& state)
    {
        current = static_cast<u32>(states.size());
        states.push_back(state);
        return current;
    }

    void draw_list_t::box(const box_t& b)
    {
        u32 texture = TAU_UI_NO_TEXTURE;
        if (b.texture.is_valid())
        {
            const texture_t* loaded = assets::get(b.texture);
            if (!loaded) { return; }
            texture = loaded->bindless_id;
        }
        const vec2 size = {b.rect.max.x - b.rect.min.x, b.rect.max.y - b.rect.min.y};
        if (!(size.x > 0.0f) || !(size.y > 0.0f)) { return; }

        // opposite corners share the shorter side
        const f32 most = std::min(size.x, size.y) * 0.5f;
        const auto radius = [most](f32 r) { return std::min(r, most); };
        quads.push_back({
            .rect = {b.rect.min.x, b.rect.min.y, b.rect.max.x, b.rect.max.y},
            .uv_min = unorm16x2(b.uv.min),
            .uv_max = unorm16x2(b.uv.max),
            .color = b.color.packed(),
            .border_color = b.border_color.packed(),
            .radii_top = radii2(radius(b.radii.x), radius(b.radii.y)),
            .radii_bottom = radii2(radius(b.radii.z), radius(b.radii.w)),
            .texture = texture,
            .state_kind = current | TAU_UI_BOX << TAU_UI_KIND_SHIFT,
            .border = b.border,
            .blur = b.blur,
            .range = 0.0f,
            ._pad = 0,
        });
    }

    void draw_list_t::text(const font_t& font, const text_layout_t& layout, vec2 at, const text_look_t& look)
    {
        const f32 size = layout.size;
        const vec2 half_texel = {0.5f / static_cast<f32>(font.atlas_width), 0.5f / static_cast<f32>(font.atlas_height)};
        const f32 range = font.range / font.texels_per_em * size;

        // the whole run at once: no glyph's outline lies over its neighbour
        const auto run = [&](vec2 origin, color_t color, f32 grow, f32 blur)
        {
            for (const placed_glyph_t& placed : layout.glyphs)
            {
                if (placed.glyph >= font.glyphs.size()) { continue; }
                const font_glyph_t& g = font.glyphs[placed.glyph];
                if (g.u0 == g.u1) { continue; }
                const f32 x = origin.x + placed.x;
                const f32 y = origin.y + placed.y;
                quads.push_back({
                    .rect = {x + g.min_x * size, y + g.min_y * size, x + g.max_x * size, y + g.max_y * size},
                    .uv_min = unorm16x2({static_cast<f32>(g.u0) * half_texel.x, static_cast<f32>(g.v0) * half_texel.y}
                      ),
                    .uv_max = unorm16x2({static_cast<f32>(g.u1) * half_texel.x, static_cast<f32>(g.v1) * half_texel.y}
                      ),
                    .color = color.packed(),
                    .border_color = 0,
                    .radii_top = 0,
                    .radii_bottom = 0,
                    .texture = font.atlas.id(),
                    .state_kind = current | TAU_UI_GLYPH << TAU_UI_KIND_SHIFT,
                    .border = grow,
                    .blur = blur,
                    .range = range,
                    ._pad = 0,
                });
            }
        };
        const bool outlined = look.outline > 0.0f && look.outline_color.a > 0;
        if (look.shadow_color.a > 0)
        {
            run({at.x + look.shadow_offset.x, at.y + look.shadow_offset.y}, look.shadow_color,
                outlined ? look.outline : 0.0f, look.shadow_blur);
        }
        if (outlined) { run(at, look.outline_color, look.outline, 0.0f); }
        if (look.color.a > 0) { run(at, look.color, 0.0f, 0.0f); }
    }
} // namespace tau::ui
