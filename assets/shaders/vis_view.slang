// debug views of the visibility buffer into the colour output (raw values, no post)
import tau_cull;
import tau_gbuffer;
import tau_decals;
import tau_lighting;
import tau_trace;

#include "tau/rhi/shader_shared.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_view(uint3 tid: SV_DispatchThreadID)
{
    const VisViewParams p = getBufferAs<VisViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    const uint id = getStorageImageUint(p.vis)[tid.xy];
    float3 c = 0.0f;
    if (id != TAU_VIS_NONE)
    {
        const uint cluster = id >> TAU_MESHLET_TRIANGLE_BITS;
        const uint2 e = getBufferAs<uint2>(p.clusters)[cluster];
        // the cluster's array position changes every frame (atomics): colours from instance + meshlet instead
        const uint meshlet_key = hash_u32(e.x) ^ (e.y & TAU_VIS_MESHLET_MASK);
        const uint triangle = id & ((1u << TAU_MESHLET_TRIANGLE_BITS) - 1u);
        switch (p.view)
        {
        case TAU_DEBUG_VIEW_VIS_INSTANCE: c = hash_color(e.x); break;
        case TAU_DEBUG_VIEW_VIS_MESHLET: c = hash_color(meshlet_key); break;
        case TAU_DEBUG_VIEW_VIS_TRIANGLE: c = hash_color(hash_u32(meshlet_key) ^ triangle); break;
        case TAU_DEBUG_VIEW_VIS_LOD: c = lod_tint((e.y >> TAU_VIS_LOD_SHIFT) & 7u); break;
        case TAU_DEBUG_VIEW_VIS_PHASE:
            c = (e.y >> TAU_VIS_PHASE_SHIFT) != 0u ? float3(1.0f, 0.35f, 0.1f) : float3(0.25f, 0.45f, 1.0f);
            break;
        // reverse z: depth = near / distance; log scale, white at 0.25 m, black past 250 m
        default:
        {
            const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
            const float t = d > 0.0f ? view_depth(d) : 1e30f;
            c = 1.0f - saturate(log2(max(abs(t), 0.25f) / 0.25f) / log2(1e3f));
            break;
        }
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}

// the instance slot under one pixel (editor picking), ~0 for none
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_vis_pick()
{
    const VisPickParams p = getBufferAs<VisPickParams>(pc.object_buffer)[0];
    const uint id = getStorageImageUint(p.vis)[uint2(p.x, p.y)];
    uint slot = id == TAU_VIS_NONE ? 0xFFFFFFFFu : getBufferAs<uint2>(p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x;
    // a transparent surface in front of the drawn one (or the sky): the camera's ray through the pixel, nearest wins
    if (p.transparent != 0u)
    {
        const float2 ndc = (float2(p.x, p.y) + 0.5f) * globals.inv_render_size * 2.0f - 1.0f;
        const float depth = getTexture(p.depth).Load(int3(p.x, p.y, 0)).r;
        const float4 mid = mul(globals.inv_view_proj_rel, float4(ndc, 0.5f, 1.0f));
        float tmax = 1e30f;
        if (depth > 0.0f)
        {
            const float4 s = mul(globals.inv_view_proj_rel, float4(ndc, depth, 1.0f));
            tmax = length(s.xyz / s.w);
        }
        TraceHit hit;
        if (trace_closest(globals.camera_pos.xyz, normalize(mid.xyz / mid.w), tmax, TAU_RAY_MASK_TRANSPARENT, hit))
        {
            slot = hit.instance;
        }
    }
    getStorageImageUint(p.result)[uint2(0, 0)] = slot;
}

// debug views of the G-buffer (raw values)
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_gbuffer_view(uint3 tid: SV_DispatchThreadID)
{
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    float3 c = 0.0f;
    bool linear = false;
    // coverage from the depth: a +z normal encodes to the clear value
    const bool covered = getTexture(p.depth).Load(int3(tid.xy, 0)).r > 0.0f;
    switch (p.view)
    {
    // stored sRGB-encoded: decoded, the output encodes it again
    case TAU_DEBUG_VIEW_GBUFFER_ALBEDO:
        c = srgb_to_linear(getStorageImage(p.albedo)[tid.xy].rgb);
        linear = true;
        break;
    case TAU_DEBUG_VIEW_GBUFFER_GEO_NORMAL:
    {
        const float4 n = getStorageImage(p.normal)[tid.xy];
        c = covered ? oct_decode(n.zw) * 0.5f + 0.5f : 0.0f;
        break;
    }
    case TAU_DEBUG_VIEW_GBUFFER_ROUGHNESS: c = getStorageImage(p.material)[tid.xy].r; break;
    case TAU_DEBUG_VIEW_GBUFFER_METALLIC: c = getStorageImage(p.material)[tid.xy].g; break;
    // half bright at 1 nit, hue kept
    case TAU_DEBUG_VIEW_GBUFFER_EMISSION:
    {
        const float3 e = getStorageImage(p.emissive)[tid.xy].rgb;
        c = e / (1.0f + max(e.x, max(e.y, e.z)));
        linear = true;
        break;
    }
    // green: the pixel reprojects (through its motion) onto a surface last frame's depth and normal agree with;
    // red: disoccluded or off screen; magenta: no history; black: nothing drawn
    case TAU_DEBUG_VIEW_HISTORY_CHECK:
    {
        const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
        if (d <= 0.0f) { break; }
        if (p.history_valid == 0u)
        {
            c = float3(1.0f, 0.0f, 1.0f);
            break;
        }
        const float2 uv = (float2(tid.xy) + 0.5f) / float2(size);
        const float2 prev_uv = uv + getStorageImage(p.motion)[tid.xy].xy;
        c = float3(1.0f, 0.1f, 0.05f);
        if (any(prev_uv < 0.0f) || any(prev_uv >= 1.0f)) { break; }
        const int2 prev_px = int2(prev_uv * float2(size));
        // static surfaces: the world position seen through last frame's camera
        const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, d, 1.0f));
        const float3 world = globals.camera_pos.xyz + w.xyz / w.w;
        const float4 pc = mul(globals.prev_view_proj, float4(world, 1.0f));
        const float expected = pc.z / pc.w;
        const float prev_d = getTexture(p.prev_depth).Load(int3(prev_px, 0)).r;
        const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy);
        const float4 pn = getStorageImage(p.prev_normal)[prev_px];
        const bool depth_ok = prev_d > 0.0f && abs(expected / prev_d - 1.0f) < 0.01f;
        const bool normal_ok = dot(oct_decode(pn.xy), n) > 0.906f;
        if (depth_ok && normal_ok) { c = float3(0.1f, 0.85f, 0.2f); }
        break;
    }
    // uv offset x 50, 0.5 is still
    case TAU_DEBUG_VIEW_GBUFFER_MOTION:
        c = float3(saturate(getStorageImage(p.motion)[tid.xy].xy * 50.0f + 0.5f), 0.5f);
        break;
    default:
    {
        const float4 n = getStorageImage(p.normal)[tid.xy];
        c = covered ? oct_decode(n.xy) * 0.5f + 0.5f : 0.0f;
        break;
    }
    }
    color[tid.xy] = float4(linear ? c : srgb_to_linear(c), 1.0f);
}

groupshared uint gs_touched;

// the decals (TAU_DEBUG_VIEW_VIS_DECALS) over the dimmed G-buffer normal: blue the tiles the resolve runs with decal
// code, green / yellow / orange / red one, two, three, four or more decals covering the pixel, magenta a cell touched
// by more decals than it lists
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_decal_view(uint3 tid: SV_DispatchThreadID, uint gi: SV_GroupIndex)
{
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (gi == 0u) { gs_touched = 0u; }
    GroupMemoryBarrierWithGroupSync();

    const bool inside = all(tid.xy < size);
    const float d = inside ? getTexture(p.depth).Load(int3(tid.xy, 0)).r : 0.0f;
    float3 pos = 0.0f;
    if (d > 0.0f)
    {
        const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
        const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, d, 1.0f));
        pos = globals.camera_pos.xyz + w.xyz / w.w;
        if (decals_touch(p.decals, pos, globals.camera_pos.xyz, TAU_DECAL_TOUCH_MARGIN)) { gs_touched = 1u; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!inside) { return; }

    float3 c = 0.0f;
    if (d > 0.0f)
    {
        const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy) * 0.5f + 0.5f;
        c = dot(n, float3(0.3f, 0.5f, 0.2f)) * 0.35f;
        if (gs_touched != 0u) { c = lerp(c, float3(0.1f, 0.25f, 0.8f), 0.45f); }
        const uint covering = decals_covering(p.decals, pos, globals.camera_pos.xyz);
        if (covering > 0u)
        {
            const float3 heat[4] = { float3(0.1f, 0.8f, 0.2f), float3(0.9f, 0.85f, 0.1f), float3(1.0f, 0.5f, 0.05f),
                                     float3(0.95f, 0.1f, 0.05f) };
            c = lerp(c, heat[min(covering, 4u) - 1u], 0.6f);
        }
        if (decals_overflow(p.decals, pos, globals.camera_pos.xyz)) { c = lerp(c, float3(0.9f, 0.1f, 0.9f), 0.7f); }
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}

// the light grid (TAU_DEBUG_VIEW_LIGHT_GRID) over the dimmed gbuffer normal
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_vis_light_grid_view(uint3 tid: SV_DispatchThreadID)
{
    const GbufferViewParams p = getBufferAs<GbufferViewParams>(pc.object_buffer)[0];
    RWTexture2D<float4> color = getStorageImage(p.color);
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(tid.xy >= size)) { return; }

    const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    float3 c = 0.0f;
    if (d > 0.0f)
    {
        const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
        const float4 w = mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, d, 1.0f));
        const float3 pos = globals.camera_pos.xyz + w.xyz / w.w;
        const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy) * 0.5f + 0.5f;
        c = dot(n, float3(0.3f, 0.5f, 0.2f)) * 0.35f;
        bool overflow;
        const uint listed = light_grid_listed(p.lights, pos, overflow);
        if (overflow) { c = lerp(c, float3(0.9f, 0.1f, 0.9f), 0.7f); }
        else if (listed > 0u)
        {
            const float t = saturate(float(listed - 1u) / float(TAU_LIGHT_GRID_MAX_PER_CELL / 2u));
            const float3 heat = t < 0.33f ? lerp(float3(0.1f, 0.25f, 0.9f), float3(0.1f, 0.8f, 0.2f), t / 0.33f)
                                : t < 0.66f
                                    ? lerp(float3(0.1f, 0.8f, 0.2f), float3(0.9f, 0.85f, 0.1f), (t - 0.33f) / 0.33f)
                                    : lerp(float3(0.9f, 0.85f, 0.1f), float3(0.95f, 0.1f, 0.05f), (t - 0.66f) / 0.34f);
            c = lerp(c, heat, 0.6f);
        }
    }
    color[tid.xy] = float4(srgb_to_linear(c), 1.0f);
}
