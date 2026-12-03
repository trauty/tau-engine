// the directional light's PCSS visibility in passes of its own (dir_light_shadow_filter.cpp), after the cascades and
// before the lighting, so it converges in its own history with or without TAA:
//   cs_dir_light_vis: PCSS per pixel, its taps rotated per frame; outside the cascades one ray (width 0); -1 where the
//     directional light does not reach the surface
//   cs_dir_light_temporal: last frame's visibility reprojected and clamped to this frame's 3x3 range, a short history
//     in frames (n_max); flat neighbourhoods take this frame's value
//   cs_dir_light_spatial (option): an edge-aware 16-tap disc whose radius is half the largest penumbra width nearby
//   cs_dir_light_vis_view: the debug view
import tau_globals;
import tau_gbuffer;
import tau_lighting;
import tau_noise;
import tau_shadow;
import tau_trace;

#include "tau/rhi/shader_shared.h"

static const float MAX_RADIUS_PX = 16.0f;

// camera relative
float3 view_rel(uint2 px, float depth)
{
    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, depth, 1.0f));
    return w.xyz / w.w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_vis(uint3 tid: SV_DispatchThreadID)
{
    const DirLightVisParams p = getBufferAs<DirLightVisParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    float2 o = float2(-1.0f, 0.0f);
    if (depth > 0.0f)
    {
        const float3 pos = globals.camera_pos.xyz + view_rel(tid.xy, depth);
        const float3 ng = oct_decode(getStorageImage(p.normal)[tid.xy].zw);
        if (dot(ng, globals.dir_light_direction.xyz) > 0.0f)
        {
            float vis;
            float width;
            const float2 noise = screen_noise(tid.xy, NOISE_SHADOW);
            if (!dir_light_shadow_pcss(pos, ng, noise, p.minmax, (p.flags & TAU_DIR_LIGHT_VIS_WIDTH) != 0u, vis, width))
            {
                const uint id = p.vis != 0u ? getStorageImageUint(p.vis)[tid.xy] : TAU_VIS_NONE;
                const float3 origin = offset_ray_origin(pos, ng, drawn_lod(p.clusters, id));
                vis = trace_visible(origin, globals.dir_light_direction.xyz, 1e5f, TAU_RAY_MASK_SHADOW) ? 1.0f : 0.0f;
                width = 0.0f;
            }
            o = float2(vis, width);
        }
    }
    getStorageImage(p.raw)[tid.xy] = float4(o, 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_temporal(uint3 tid: SV_DispatchThreadID)
{
    const DirLightVisParams p = getBufferAs<DirLightVisParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    const int2 px = int2(tid.xy);
    const int2 last = int2(globals.render_size) - 1;
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    RWTexture2D<float4> out = getStorageImage(p.hist_out);
    const float v = raw[px].x;
    const float depth = getTexture(p.depth).Load(int3(px, 0)).r;
    if (depth <= 0.0f || v < 0.0f)
    {
        out[px] = float4(v, 1.0f, 0.0f, 0.0f);
        return;
    }
    // this frame's 3x3 range (lit samples only)
    float lo = 1.0f;
    float hi = 0.0f;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            const float r = raw[clamp(px + int2(x, y), 0, last)].x;
            if (r >= 0.0f)
            {
                lo = min(lo, r);
                hi = max(hi, r);
            }
        }
    }
    // flat (fully lit or shadowed around): any history clamps to this frame's value, the count is full
    if (lo == hi)
    {
        out[px] = float4(v, p.n_max, 0.0f, 0.0f);
        return;
    }
    if ((p.flags & TAU_DIR_LIGHT_VIS_HISTORY) == 0u)
    {
        out[px] = float4(v, 1.0f, 0.0f, 0.0f);
        return;
    }

    const float2 uv = (float2(px) + 0.5f) * globals.inv_render_size;
    const float3 pos = globals.camera_pos.xyz + view_rel(tid.xy, depth);
    const float3 ng = oct_decode(getStorageImage(p.normal)[px].zw);
    const float2 motion = getStorageImage(p.motion)[px].xy;
    const float4 pclip = mul(globals.prev_view_proj, float4(pos, 1.0f));
    const float expect = pclip.z / pclip.w;
    // jitter-free: a still camera reads its own pixel's history
    const float2 pp = (uv + motion) * float2(globals.render_size) - 0.5f;
    const int2 p0 = int2(floor(pp));
    const float2 fr = pp - float2(p0);
    Texture2D prev_depth = getTexture(p.prev_depth);
    RWTexture2D<float4> prev_normal = getStorageImage(p.prev_normal);
    RWTexture2D<float4> hist = getStorageImage(p.hist_in);
    // a texel the directional light did not reach (V < 0) is not averaged in
    float hv = 0.0f;
    float hvw = 0.0f;
    float hn = 0.0f;
    float hw = 0.0f;
    for (uint i = 0; i < 4; i++)
    {
        const int2 q = p0 + int2(i & 1u, i >> 1u);
        if (any(q < 0) || any(q > last)) { continue; }
        const float pd = prev_depth.Load(int3(q, 0)).r;
        const float3 pn = oct_decode(prev_normal[q].zw);
        if (pd <= 0.0f || abs(pd - expect) > 0.03f * expect || dot(pn, ng) < 0.8f) { continue; }
        const float2 h = hist[q].xy;
        const float w = ((i & 1u) != 0u ? fr.x : 1.0f - fr.x) * ((i >> 1u) != 0u ? fr.y : 1.0f - fr.y);
        const float cw = h.x >= 0.0f ? w : 0.0f;
        hv += h.x * cw;
        hvw += cw;
        hn += h.y * w;
        hw += w;
    }
    float2 o = float2(v, 1.0f);
    if (hw > 1e-3f)
    {
        const float n = min(hn / hw + 1.0f, p.n_max);
        if (hvw > 1e-3f) { o.x = lerp(clamp(hv / hvw, lo, hi), v, 1.0f / n); }
        o.y = n;
    }
    out[px] = float4(o, 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_spatial(uint3 tid: SV_DispatchThreadID)
{
    const DirLightVisParams p = getBufferAs<DirLightVisParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    const int2 px = int2(tid.xy);
    const int2 last = int2(globals.render_size) - 1;
    RWTexture2D<float4> hist = getStorageImage(p.hist_out);
    RWTexture2D<float4> out = getStorageImage(p.out);
    const float h = hist[px].x;
    Texture2D depths = getTexture(p.depth);
    const float depth = depths.Load(int3(px, 0)).r;
    if (depth <= 0.0f || h < 0.0f)
    {
        out[px] = float4(h, 0.0f, 0.0f, 0.0f);
        return;
    }
    RWTexture2D<float4> normals = getStorageImage(p.normal);
    const float3 ng = oct_decode(normals[px].zw);
    // metres per pixel here
    const float px_size = length(view_rel(tid.xy, depth)) * p.pixel_spread;

    // the largest penumbra width around (the centre + a sparse ring at 8 px): occluded samples carry one; where this
    // frame's samples there agree with the history (fully lit or shadowed) there is nothing to filter
    RWTexture2D<float4> raw = getStorageImage(p.raw);
    float w = raw[px].y;
    bool agree = h == 0.0f || h == 1.0f;
    for (uint i = 0; i < 8; i++)
    {
        const float2 rq = raw[clamp(px + int2(POISSON16[i * 2] * 8.0f), 0, last)].xy;
        w = max(w, rq.y);
        agree = agree && (rq.x < 0.0f || rq.x == h);
    }
    const float radius = agree ? 0.0f : min(w * 0.5f / max(px_size, 1e-5f), MAX_RADIUS_PX);
    float o = h;
    if (radius >= 0.5f)
    {
        const float a = screen_noise(tid.xy, NOISE_SHADOW_SPATIAL).x * 6.2831853f;
        const float2x2 rot = float2x2(cos(a), -sin(a), sin(a), cos(a));
        float sum = h;
        float wsum = 1.0f;
        for (uint i = 0; i < 16; i++)
        {
            const int2 q = px + int2(round(mul(rot, POISSON16[i]) * radius));
            if (any(q < 0) || any(q > last)) { continue; }
            const float d = depths.Load(int3(q, 0)).r;
            if (d <= 0.0f) { continue; }
            const float vq = hist[q].x;
            if (vq < 0.0f) { continue; }
            const float3 nq = oct_decode(normals[q].zw);
            const float wq = saturate(1.0f - abs(depth / d - 1.0f) * 50.0f) * pow(saturate(dot(ng, nq)), 8.0f);
            sum += vq * wq;
            wsum += wq;
        }
        o = sum / wsum;
    }
    out[px] = float4(o, 0.0f, 0.0f, 0.0f);
}

// the directional light's visibility as the lighting sees it, grey (the filter's mask, else the inline PCF or the ray),
// dark red where the directional light does not reach the surface, blue tinted outside the cascades (one ray there)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_dir_light_vis_view(uint3 tid: SV_DispatchThreadID)
{
    // GbufferViewParams.albedo: the filter's visibility, 0: none
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }
    const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    float3 c = 0.0f;
    if (d > 0.0f)
    {
        const float3 pos = globals.camera_pos.xyz + view_rel(tid.xy, d);
        const float3 ng = oct_decode(getStorageImage(p.normal)[tid.xy].zw);
        const bool reached =
            (globals.dir_light_flags & TAU_DIR_LIGHT_VALID) != 0u && dot(ng, globals.dir_light_direction.xyz) > 0.0f;
        const DrawnLod lod = drawn_lod(p.clusters, p.vis != 0u ? getStorageImageUint(p.vis)[tid.xy] : TAU_VIS_NONE);
        const float v = p.albedo != 0u ? getStorageImage(p.albedo)[tid.xy].x
                      : reached         ? dir_light_visibility(pos, ng, lod)
                                        : -1.0f;
        if (v < 0.0f) { c = float3(0.25f, 0.0f, 0.0f); }
        else
        {
            const float border =
                (p.albedo != 0u ? TAU_DIR_LIGHT_SHADOW_MAX_RADIUS + 2.0f : 4.0f) / float(globals.dir_light_shadow_res);
            float4 q;
            const bool mapped =
                (globals.dir_light_flags & TAU_DIR_LIGHT_MAPS) != 0u && dir_light_cascade_at(pos, ng, border, q) >= 0;
            c = mapped ? float3(v) : float3(0.6f, 0.7f, 1.0f) * v;
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}
