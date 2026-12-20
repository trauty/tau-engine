// the volumetric fog over the lit image (volumetrics.h): colour x transmittance + in-scattered radiance at each pixel's
// view depth (the sky at the grid's far end), the height fog and the volumes beyond the grid behind it (tau_fog.slang
// fog_beyond), the dense volumes' march over the grid (fog_dense.slang: its in-scatter less the grid's it hides, its
// transmittance), the per-pixel lights' in-scatter (fog_lights.slang); the transparent surfaces are drawn over the
// result and fogged at their own depth (transparent.slang). A region pixel (switch REGIONS) reads the virtual grid
// (pc.material_buffer: its FogData), the medium beyond it in the world past each surface its ray crosses; the march's
// and the per-pixel lights' texels of its own region only (the view's pixels too)
import tau_fog;
import tau_globals;
import tau_regions;
import tau_view;

#include "tau/rhi/shader_shared.h"

// fog_beyond along a region pixel's ray, in pieces where it crosses its chain's surfaces, each in the world past them
float4 fog_beyond_regions<let VOLUMES : bool>(FogData* f, float2 uv, float d, uint region)
{
    const float4 none = float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (f == nullptr) { return none; }
    const bool volumes = VOLUMES && (f.flags & TAU_FOG_BEYOND_VOLUMES) != 0u;
    if ((f.flags & TAU_FOG_BEYOND) == 0u || (f.density <= 0.0f && !volumes)) { return none; }
    if (d > 0.0f && d <= f.far) { return none; }
    const float3 o = froxel_world(uv, f.far);
    const float3 dir = normalize(o - globals.camera_pos.xyz);
    const float t_end = d > 0.0f ? (d - f.far) * froxel_ray_scale(uv) : TAU_FOG_FAR;
    const RegionChain c = region_chain(region);
    float4 r = none;
    float t0 = 0.0f;
    for (uint k = 0u; k <= c.count; ++k)
    {
        const float t1 = k < c.count ? min(c.crossing(k, o, dir, t0), t_end) : t_end;
        if (t1 > t0)
        {
            const RegionFrame w = chain_frame(c, k);
            const float4 s = fog_beyond_ray<VOLUMES>(f, w.point(o + dir * t0), w.dir(dir), t1 - t0, volumes);
            r = float4(r.rgb + r.a * s.rgb, r.a * s.a);
        }
        t0 = t1;
    }
    return r;
}

// VOLUMES: some volume reaches past the grid (TAU_FOG_BEYOND_VOLUMES); REGIONS: the view has regions
[shader("compute")]
[numthreads(8, 8, 1)]
void cs_fog_apply<let VOLUMES : bool, let REGIONS : bool>(uint3 tid: SV_DispatchThreadID)
{
    const FogApplyParams p = getBufferAs<FogApplyParams>(pc.object_buffer)[0];
    if (any(tid.xy >= globals.render_size)) { return; }
    FogData* f = fog_data();
    const float4 c = getStorageImage(p.in_color)[tid.xy];
    const float depth = getTexture(p.depth).Load(int3(tid.xy, 0)).r;
    const float2 uv = (float2(tid.xy) + 0.5f) * globals.inv_render_size;
    const float d = depth > 0.0f ? view_depth(depth) : 0.0f;
    const uint region = REGIONS ? pixel_region(tid.xy) : 0u;
    float4 fog;
    if (REGIONS && region != 0u)
    {
        // the grid as the main camera sees it through the region's links, the medium beyond in their worlds
        const float4 near = froxel_fog((FogData*)pc.material_buffer, uv, d);
        const float4 beyond = fog_beyond_regions<VOLUMES>(f, uv, d, region);
        if ((f.flags & TAU_FOG_DENSE_MARCH) != 0u)
        {
            const float4 dense = fog_dense_at_region(f, tid.xy, d, region);
            const float t = near.a * dense.a;
            fog = float4(near.rgb + dense.rgb + t * beyond.rgb, t * beyond.a);
        }
        else { fog = float4(near.rgb + near.a * beyond.rgb, near.a * beyond.a); }
    }
    else if (f != nullptr && (f.flags & TAU_FOG_DENSE_MARCH) != 0u)
    {
        // the grid, the march inside it, the medium beyond both
        const float4 near = froxel_fog(f, uv, d);
        const float4 dense = REGIONS ? fog_dense_at_region(f, tid.xy, d, 0u) : fog_dense_at(f, tid.xy, d);
        const float4 beyond = fog_beyond<VOLUMES>(f, uv, d);
        const float t = near.a * dense.a;
        fog = float4(near.rgb + dense.rgb + t * beyond.rgb, t * beyond.a);
    }
    else { fog = fog_at<VOLUMES>(f, uv, d); }
    fog.rgb += REGIONS ? fog_pixel_lights_region(f, tid.xy, d, region) : fog_pixel_lights(f, tid.xy, d);
    float4 o;
    if (p.view == TAU_DEBUG_VIEW_FOG_INSCATTER) { o = float4(fog.rgb, 1.0f); }
    else if (p.view == TAU_DEBUG_VIEW_FOG_TRANSMITTANCE) { o = float4(fog.aaa, 1.0f); }
    else { o = float4(c.rgb * fog.a + fog.rgb, c.a); }
    getStorageImage(p.out_color)[tid.xy] = all(isfinite(o)) ? o : float4(0.0f, 0.0f, 0.0f, c.a);
}
