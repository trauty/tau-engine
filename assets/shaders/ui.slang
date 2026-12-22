// the game's UI over the output (ui_pass.cpp): rounded boxes and glyphs' distance fields, a quad each
import tau_color;
import tau_globals;

#include "tau/render/ui_shared.h"

struct UiVertexOut
{
    float4 position : SV_Position;
    // in the state's pixels, from the box's centre
    float2 local : TEXCOORD0;
    float2 uv : TEXCOORD1;
    nointerpolation float4 clip : TEXCOORD2;
    nointerpolation uint quad : TEXCOORD3;
    // output pixels per pixel of the state
    nointerpolation float scale : TEXCOORD4;
    nointerpolation float opacity : TEXCOORD5;
    nointerpolation float4 color : COLOR0;
    // the half size of a box's middle, where its colour is all there is; negative: none
    nointerpolation float2 plain : TEXCOORD6;
};

float2 unpack_unorm(uint v) { return float2(v & 0xffffu, v >> 16) / 65535.0f; }
float2 unpack_radii(uint v) { return float2(v & 0xffffu, v >> 16) / 8.0f; }
float4 unpack_color(uint v)
{ return float4(v & 0xffu, (v >> 8) & 0xffu, (v >> 16) & 0xffu, v >> 24) / 255.0f; }

[shader("vertex")]
UiVertexOut vs_ui(uint vertex_id: SV_VertexID)
{
    static const float2 CORNERS[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(1.0f, 1.0f),
        float2(0.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f),
    };
    const uint index = vertex_id / 6;
    const UiQuad q = getBufferAs<UiQuad>(pc.object_buffer)[index];
    const UiState s = getBufferAs<UiState>(pc.material_buffer)[q.state_kind & TAU_UI_STATE_MASK];

    UiVertexOut out;
    out.quad = index;
    out.clip = s.clip;
    out.opacity = s.opacity;
    out.scale = sqrt(max(abs(s.axis_x.x * s.axis_y.y - s.axis_x.y * s.axis_y.x), 1e-8f));

    const float2 size = q.rect.zw - q.rect.xy;
    // a box's soft edge and its last pixel's coverage lie outside its rect; a glyph's quad holds its whole field
    const bool box = q.state_kind >> TAU_UI_KIND_SHIFT == TAU_UI_BOX;
    const float grow = box ? q.blur + 1.0f / out.scale : 0.0f;
    const float2 corner = CORNERS[vertex_id % 6];
    const float2 at = lerp(-grow, size + grow, corner);
    out.local = at - size * 0.5f;
    out.color = unpack_color(q.color);
    out.plain = -1.0f;
    if (box && q.texture == TAU_UI_NO_TEXTURE)
    {
        const float2 top = unpack_radii(q.radii_top);
        const float2 bottom = unpack_radii(q.radii_bottom);
        const float edge = max(max(max(top.x, top.y), max(bottom.x, bottom.y)), q.border + 1.0f / out.scale);
        out.plain = size * 0.5f - max(edge, q.blur);
    }
    out.uv = lerp(unpack_unorm(q.uv_min), unpack_unorm(q.uv_max), at / size);

    const float2 p = q.rect.xy + at;
    const float2 pixel = s.axis_x * p.x + s.axis_y * p.y + s.offset;
    // the target's size
    const float2 size_of_target = float2(pc.texture_id & 0xffffu, pc.texture_id >> 16);
    out.position = float4(pixel / size_of_target * 2.0f - 1.0f, 0.0f, 1.0f);
    return out;
}

// the signed distance to a box with a radius per corner (from the left top clockwise), negative inside
float rounded_box(float2 p, float2 half_size, float4 radii)
{
    const float r = p.y < 0.0f ? (p.x < 0.0f ? radii.x : radii.y) : (p.x < 0.0f ? radii.w : radii.z);
    const float2 d = abs(p) - half_size + r;
    return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f)) - r;
}

// how much of a pixel an edge `distance` pixels inside covers
float coverage(float distance, float blur)
{ return blur > 0.0f ? smoothstep(-blur, blur, distance) : saturate(distance + 0.5f); }

// a glyph, or a box's edge, border and texture: the colour changed, the pixel's coverage
float shade(UiVertexOut input, inout float4 color)
{
    const UiQuad q = getBufferAs<UiQuad>(pc.object_buffer)[input.quad];
    if (q.state_kind >> TAU_UI_KIND_SHIFT == TAU_UI_GLYPH)
    {
        const float4 field = getTexture(q.texture).SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), input.uv, 0.0f);
        // sharp corners by the three channels' median; grown or blurred, the true distance: round corners
        const float sharp = max(min(field.r, field.g), min(max(field.r, field.g), field.b));
        const float distance = q.border > 0.0f || q.blur > 0.0f ? field.a : sharp;
        // tiny text: never softer than a pixel
        const float range = max(q.range * input.scale, 1.0f);
        // the field ends half its range outside: past it the quad itself would show
        const float grown = min(q.border * input.scale, range * 0.5f - 0.5f);
        const float blur = min(q.blur * input.scale, range * 0.5f - grown);
        return coverage((distance - 0.5f) * range + grown, blur);
    }
    else
    {
        const float2 half_size = (q.rect.zw - q.rect.xy) * 0.5f;
        const float4 radii = float4(unpack_radii(q.radii_top), unpack_radii(q.radii_bottom));
        const float distance = -rounded_box(input.local, half_size, radii);
        const float cover = coverage(distance * input.scale, q.blur * input.scale);
        if (q.texture != TAU_UI_NO_TEXTURE)
        {
            const float4 texel = getTexture(q.texture).Sample(getSampler(SAMPLER_LINEAR_CLAMP), input.uv);
            color *= float4(linear_to_srgb(texel.rgb), texel.a);
        }
        if (q.border > 0.0f)
        {
            // the border over nothing, not over the fill: a clear one shows what is behind
            const float4 border = unpack_color(q.border_color);
            const float inside = coverage((distance - q.border) * input.scale, 0.0f);
            const float alpha = lerp(border.a, color.a, inside);
            color.rgb = lerp(border.rgb * border.a, color.rgb * color.a, inside) / max(alpha, 1e-5f);
            color.a = alpha;
        }
        return cover;
    }
}

[RenderTargetsConfig]
struct FragmentOut
{
    // premultiplied
    [RenderTarget("SwapchainGamma")]
    float4 color : SV_Target0;
};

[shader("fragment")]
[Raster("vs_ui", "TransparentPremultiplied", 0, 0, "None")]
FragmentOut fs_ui(UiVertexOut input)
{
    float4 color = input.color;
    float cover = 1.0f;
    if (any(abs(input.local) >= input.plain)) { cover = shade(input, color); }

    // a clip edge between two pixels covers its share
    const float2 clipped = min(input.position.xy - input.clip.xy, input.clip.zw - input.position.xy);
    cover *= saturate(clipped.x + 0.5f) * saturate(clipped.y + 0.5f);

    const float alpha = color.a * cover * input.opacity;
    const bool gamma = (pc.custom_data & TAU_UI_GAMMA_TARGET) != 0u;
    FragmentOut out;
    out.color = float4((gamma ? color.rgb : srgb_to_linear(color.rgb)) * alpha, alpha);
    return out;
}
