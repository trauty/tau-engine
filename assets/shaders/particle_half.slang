// around a list's half-resolution layers (render/particles.h), each draw over its sprites' rectangle:
//   fs_particle_half_depth  the depth they are tested against and fade at: 2x2 pixels' mean, across an edge their
//                           nearest or farthest in turns, so a thin thing in front and what is behind it both have texels
//   fs_particle_over        a layer over the image, from the texels at the pixel's depth; the image's alpha as the
//                           full-resolution sprites leave it
import tau_globals;
import tau_particle_layers;
import tau_view;

#include "tau/rhi/shader_shared.h"

ParticleDrawParams* params() { return (ParticleDrawParams*)pc.object_buffer; }

struct RectVertex
{
    float4 position : SV_Position;
};

// two triangles over pixels lo..hi and a margin; z just behind the near plane, which is what a view region's depth holds
// outside it
RectVertex rect_vertex(uint vertex_id, float2 lo, float2 hi, float margin)
{
    const uint k = vertex_id < 3u ? vertex_id : 6u - vertex_id;
    const float2 size = float2(globals.render_size);
    const float2 px = lerp(max(lo - margin, 0.0f), min(hi + margin, size), float2(k & 1u, k >> 1u));
    RectVertex o;
    o.position = float4(px * globals.inv_render_size * 2.0f - 1.0f, 0.99999f, 1.0f);
    return o;
}

// all layers' rectangle; pc.custom_data: how many
[shader("vertex")]
RectVertex vs_particle_half_depth(uint vertex_id: SV_VertexID)
{
    float2 lo = float2(globals.render_size);
    float2 hi = 0.0f;
    for (uint i = 0; i < pc.custom_data; ++i)
    {
        const ParticleLayer l = particle_layer(params().counters, i);
        if (any(l.hi <= l.lo)) { continue; }
        lo = min(lo, l.lo);
        hi = max(hi, l.hi);
    }
    if (any(hi <= lo)) { return { float4(2.0f, 2.0f, 2.0f, 1.0f) }; }
    return rect_vertex(vertex_id, lo, hi, 8.0f);
}

[shader("fragment")]
[Raster("vs_particle_half_depth", "Opaque", 1, 1, "None")]
[DepthState("Always", 0)]
void fs_particle_half_depth(RectVertex v, out float depth: SV_Depth)
{
    const int2 at = int2(v.position.xy);
    const int2 last = int2(globals.render_size) - 1;
    Texture2D t = getTexture(params().depth);
    const float a = t.Load(int3(min(at * 2, last), 0)).r;
    const float b = t.Load(int3(min(at * 2 + int2(1, 0), last), 0)).r;
    const float c = t.Load(int3(min(at * 2 + int2(0, 1), last), 0)).r;
    const float d = t.Load(int3(min(at * 2 + int2(1, 1), last), 0)).r;
    const float near = max(max(a, b), max(c, d));
    const float far = min(min(a, b), min(c, d));
    // a floor's slope is no edge: turns would show in where the smoke fades at it
    const float edge = saturate((near - far) / max(near, 1e-9f) * 20.0f - 1.0f);
    depth = lerp(0.25f * (a + b + c + d), ((at.x ^ at.y) & 1) != 0 ? near : far, edge);
}

// pc.custom_data: the layer
[shader("vertex")]
RectVertex vs_particle_over(uint vertex_id: SV_VertexID)
{
    const ParticleLayer l = particle_layer(params().counters, pc.custom_data);
    return rect_vertex(vertex_id, l.lo, l.hi, 4.0f);
}

[RenderTargetsConfig]
struct OverOut
{
    [RenderTarget("RGBA16_FLOAT")]
    float4 color : SV_Target0;
};

[shader("fragment")]
[Raster("vs_particle_over", "TransparentLayer", 1, 0, "None")]
OverOut fs_particle_over(RectVertex v)
{
    Texture2D layer = getTexture(params().layers[pc.custom_data]);
    Texture2D half_depth = getTexture(params().half_depth);
    uint2 size;
    layer.GetDimensions(size.x, size.y);
    const float2 inv = 1.0f / float2(size);
    const float2 at = v.position.xy * 0.5f;
    const int2 base = int2(floor(at - 0.5f));
    // the depths of base + (0, 1), (1, 1), (1, 0), (0, 0)
    const float4 depths = half_depth.GatherRed(getSampler(SAMPLER_NEAREST_CLAMP), float2(base + 1) * inv);
    const float z = view_depth(max(getTexture(params().depth).Load(int3(int2(v.position.xy), 0)).r, 1e-9f));
    const float4 off = abs(globals.projection[2][3] / max(depths, 1e-9f) - z) / z;

    float4 c;
    if (all(off < 0.02f)) { c = layer.SampleLevel(getSampler(SAMPLER_LINEAR_CLAMP), at * inv, 0.0f); }
    else
    {
        const float2 f = at - 0.5f - float2(base);
        const float4 near = float4((1.0f - f.x) * f.y, f.x * f.y, f.x * (1.0f - f.y), (1.0f - f.x) * (1.0f - f.y));
        // a slope's differences count little, an edge's shut the other side out
        float4 w = (near + 1e-3f) / (0.0025f + off * off);
        w /= dot(w, 1.0f);
        const int2 last = int2(size) - 1;
        c = layer.Load(int3(clamp(base + int2(0, 1), 0, last), 0)) * w.x +
            layer.Load(int3(clamp(base + int2(1, 1), 0, last), 0)) * w.y +
            layer.Load(int3(clamp(base + int2(1, 0), 0, last), 0)) * w.z +
            layer.Load(int3(clamp(base, 0, last), 0)) * w.w;
    }
    OverOut o;
    o.color = float4(c.rgb, 1.0f - c.a);
    return o;
}
