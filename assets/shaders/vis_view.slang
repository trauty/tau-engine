// debug views of the visibility buffer into the colour output (raw values, no post)
import tau_cull;
import tau_gbuffer;
import tau_gi_screen;
import tau_history;
import tau_decals;
import tau_lighting;
import tau_lights;
import tau_regions;
import tau_shadow;
import tau_trace;
import tau_view;
import tau_color;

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

// the surface under one pixel (editor picking): TAU_VIS_PICK_WORDS
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_vis_pick()
{
    const VisPickParams p = getBufferAs<VisPickParams>(pc.object_buffer)[0];
    const uint id = getStorageImageUint(p.vis)[uint2(p.x, p.y)];
    uint slot = id == TAU_VIS_NONE ? TAU_INSTANCE_NONE : getBufferAs<uint2>(p.clusters)[id >> TAU_MESHLET_TRIANGLE_BITS].x;
    const float2 uv = (float2(p.x, p.y) + 0.5f) * globals.inv_render_size;
    const float4 mid = unproject_rel(uv, 0.5f);
    const float3 dir = normalize(mid.xyz / mid.w);
    float tmax = 1e30f;
    float3 normal = 0.0f;
    // a view region's pixel: the view's own surface it shows through, the ray up to it
    const uint region = p.regions != 0 ? pixel_region(uint2(p.x, p.y)) : 0u;
    if (region != 0u)
    {
        const VisPickRegion r = ((VisPickRegion*)p.regions)[region - 1u];
        slot = r.slot;
        const float facing = dot(r.plane.xyz, dir);
        if (facing < 0.0f) { tmax = max(-(dot(r.plane.xyz, globals.camera_pos.xyz) + r.plane.w) / facing, 0.0f); }
        normal = r.plane.xyz;
    }
    const float depth = getTexture(p.depth).Load(int3(p.x, p.y, 0)).r;
    if (region == 0u && depth > 0.0f)
    {
        tmax = length(world_rel(uv, depth));
        normal = oct_decode(getStorageImage(p.normal)[uint2(p.x, p.y)].zw);
    }
    // a transparent surface in front of the drawn one (or the sky): the camera's ray through the pixel, nearest wins
    if (p.transparent != 0u)
    {
        // rays see a clipped instance whole: a hit on its cut side is passed, a few times
        float tmin = 0.0f;
        for (uint i = 0u; i < 4u; i++)
        {
            TraceHit hit;
            if (!trace_closest(globals.camera_pos.xyz, dir, tmax, TAU_RAY_MASK_TRANSPARENT, hit, tmin)) { break; }
            Instance* inst = (Instance*)globals.instances + hit.instance;
            const float4 plane = p.planes != 0 ? ((float4*)p.planes)[hit.instance] : float4(0.0f);
            const float3 w = globals.camera_pos.xyz + dir * hit.t;
            if ((inst.flags & TAU_INSTANCE_CLIPPED) == 0u || p.planes == 0 || dot(plane.xyz, w) + plane.w >= 0.0f)
            {
                slot = hit.instance;
                tmax = hit.t;
                normal = hit_geo_normal(hit);
                break;
            }
            tmin = hit.t * 1.0001f + 1e-4f;
        }
    }
    if (dot(normal, dir) > 0.0f) { normal = -normal; }
    const float3 at = globals.camera_pos.xyz + dir * tmax;
    RWTexture2D<uint> result = getStorageImageUint(p.result);
    result[uint2(0, 0)] = slot;
    for (uint i = 0u; i < 3u; i++)
    {
        result[uint2(1u + i, 0)] = asuint(at[i]);
        result[uint2(4u + i, 0)] = asuint(normal[i]);
    }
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
    // the full-res GI's and the directional light visibility's histories by their passes' own tests
    // (history_check_color), black: nothing drawn
    case TAU_DEBUG_VIEW_GI_HISTORY:
    case TAU_DEBUG_VIEW_DIR_LIGHT_HISTORY:
    {
        const float d = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
        if (d <= 0.0f) { break; }
        HistoryWeight r = { 0.0f };
        if (p.history_valid != 0u)
        {
            const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
            const float3 pos = globals.camera_pos.xyz + world_rel(uv, d);
            const float3 ng = oct_decode(getStorageImage(p.normal)[tid.xy].zw);
            const float2 motion = getStorageImage(p.motion)[tid.xy].xy;
            const float2 pp = history_pixel(uv, motion);
            if (p.view == TAU_DEBUG_VIEW_GI_HISTORY)
            {
                history_fetch(gi_history_guide(p.prev_depth, p.prev_normal, gi_history(pos, motion), ng), r, pp,
                              int2(globals.render_size));
            }
            else
            {
                history_fetch(dir_light_history_guide(p.prev_depth, p.prev_normal, pos, ng), r, pp,
                              int2(globals.render_size));
            }
        }
        c = history_check_color(p.history_valid != 0u, r.hw);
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
// by more decals than it lists; a region pixel in its world, alpha its cell's listed count + 128 where it overflows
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
    DecalRefs decals = p.decals;
    if (d > 0.0f)
    {
        const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
        const RegionFrame f = region_frame(tid.xy);
        pos = f.point(world_pos(uv, d));
        decals = region_decals(p.decals, f.region);
        if (decals_touch(decals, pos, TAU_DECAL_TOUCH_MARGIN)) { gs_touched = 1u; }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!inside) { return; }

    float3 c = 0.0f;
    uint listed = 0u;
    bool overflow = false;
    if (d > 0.0f)
    {
        const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy) * 0.5f + 0.5f;
        c = dot(n, float3(0.3f, 0.5f, 0.2f)) * 0.35f;
        if (gs_touched != 0u) { c = lerp(c, float3(0.1f, 0.25f, 0.8f), 0.45f); }
        listed = decals_listed(decals, pos, overflow);
        const uint covering = decals_covering(decals, pos);
        if (covering > 0u)
        {
            const float3 heat[4] = { float3(0.1f, 0.8f, 0.2f), float3(0.9f, 0.85f, 0.1f), float3(1.0f, 0.5f, 0.05f),
                                     float3(0.95f, 0.1f, 0.05f) };
            c = lerp(c, heat[min(covering, 4u) - 1u], 0.6f);
        }
        if (overflow) { c = lerp(c, float3(0.9f, 0.1f, 0.9f), 0.7f); }
    }
    color[tid.xy] = float4(srgb_to_linear(c), float(listed + (overflow ? 128u : 0u)));
}

// the light grid (TAU_DEBUG_VIEW_LIGHT_GRID) over the dimmed gbuffer normal; a region pixel in its world, alpha its
// cell's listed count + 128 where it overflows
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
    uint listed = 0u;
    bool overflow = false;
    if (d > 0.0f)
    {
        const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
        const RegionFrame f = region_frame(tid.xy);
        const float3 pos = f.point(world_pos(uv, d));
        const float3 n = oct_decode(getStorageImage(p.normal)[tid.xy].xy) * 0.5f + 0.5f;
        c = dot(n, float3(0.3f, 0.5f, 0.2f)) * 0.35f;
        listed = light_grid_listed(region_lights(p.lights, f.region), pos, overflow);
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
    color[tid.xy] = float4(srgb_to_linear(c), float(listed + (overflow ? 128u : 0u)));
}
