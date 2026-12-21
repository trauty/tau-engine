// view regions (regions.h): a region pixel's G-buffer holds the far side as the view's camera sees it (depth, normals,
// motion); a pass that reads the world there (lights, shadows, probes, rays, caches) carries the pixel's points and
// directions across its region's links, and a ray's hit back for the screen. The view's own pixels: the identity. A
// screen read landing on another region's pixel is a miss; last frame's region image tells a history tap's region. A
// pass following the view's ray through the links (the fog) walks a region's chain: the world past each surface
module tau_regions;

import tau_globals;

#include "tau/rhi/shader_shared.h"

public struct RegionFrame
{
    // the view's camera space as its G-buffer holds it to the world, and back
    public float3x4 to_world;
    public float3x4 to_view;
    // 0: the view's own pixel
    public uint region;

    public float3 point(float3 p) { return mul(to_world, float4(p, 1.0f)); }
    public float3 dir(float3 d) { return mul(to_world, float4(d, 0.0f)); }
    public float3 view_point(float3 p) { return mul(to_view, float4(p, 1.0f)); }
    public float3 view_dir(float3 d) { return mul(to_view, float4(d, 0.0f)); }
};

static const float3x4 IDENTITY = float3x4(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);

public uint pixel_region(uint2 px)
{ return globals.region_ids != TAU_BINDLESS_NONE ? getStorageImageUint(globals.region_ids)[px] : 0u; }

public ViewRegion view_region(uint region) { return getBufferAs<ViewRegion>(globals.regions)[region - 1u]; }

// last frame's region id at px (0: the view's own, or no region image last frame)
public uint prev_pixel_region(uint2 px)
{ return globals.prev_region_ids != TAU_BINDLESS_NONE ? getStorageImageUint(globals.prev_region_ids)[px] : 0u; }

// the id a region's pixels had in last frame's region image (0: the view's own; TAU_REGION_NEW: new this frame)
public uint region_prev_id(uint region) { return region != 0u ? view_region(region).prev_id : 0u; }

// the links from the view to a region: their regions from level 1 on, their surfaces in the view's camera space (the
// camera's side >= 0)
public struct RegionChain
{
    public uint count;
    public uint ids[TAU_REGION_DEPTH_MAX];
    public float4 planes[TAU_REGION_DEPTH_MAX];

    // how many of its surfaces lie between the camera and p (the view's camera space): the world p lies in, 0 the
    // view's own
    public uint level_at(float3 p)
    {
        uint k = 0u;
        for (; k < count; ++k)
        {
            if (dot(planes[k].xyz, p) + planes[k].w >= 0.0f) { break; }
        }
        return k;
    }

    // the ray's distance from o along d (unit) to surface k, t0 where it does not leave the camera's side
    public float crossing(uint k, float3 o, float3 d, float t0) { return plane_crossing(planes[k], o, d, t0); }
};

// the ray's distance from o along d (unit) to a surface's plane (the camera's side >= 0), t0 where it does not leave
// the camera's side
public float plane_crossing(float4 plane, float3 o, float3 d, float t0)
{
    const float dn = dot(plane.xyz, d);
    return dn < 0.0f ? max(-(dot(plane.xyz, o) + plane.w) / dn, t0) : t0;
}

// the region at level k (at most region's own) of region's chain, 0: the view's own; read from the table, no per-thread
// array (a pass walking the pieces of a ray in a loop)
public uint chain_region(uint region, uint k)
{
    uint r = region;
    for (uint l = region != 0u ? view_region(region).level : 0u; l > k && r != 0u; --l) { r = view_region(r).parent; }
    return r;
}

// chain_prev_clip by the table walk (chain_region): p's world, past each surface from level 1 on while p lies behind it
public float4 region_prev_clip(uint region, float3 p)
{
    const uint count = region != 0u ? min(view_region(region).level, TAU_REGION_DEPTH_MAX) : 0u;
    uint k = 0u;
    for (; k < count; ++k)
    {
        const float4 plane = view_region(chain_region(region, k + 1u)).plane;
        if (dot(plane.xyz, p) + plane.w >= 0.0f) { break; }
    }
    const uint r = chain_region(region, k);
    if (r == 0u) { return mul(globals.prev_view_proj, float4(p, 1.0f)); }
    const ViewRegion v = view_region(r);
    return mul(v.prev_view_proj, float4(mul(v.to_world, float4(p, 1.0f)), 1.0f));
}

// a region's own world grids around its camera (regions.h region_t::grids), each the view's where it has none
public LightRefs region_lights(LightRefs r, uint region)
{
    if (region == 0u || globals.region_grids == 0u) { return r; }
    const RegionGrids g = ((RegionGrids*)globals.region_grids)[region - 1u];
    if (g.lights != 0u)
    {
        r.grid = g.lights;
        r.center = g.center;
    }
    return r;
}

public DecalRefs region_decals(DecalRefs r, uint region)
{
    if (region == 0u || globals.region_grids == 0u) { return r; }
    const RegionGrids g = ((RegionGrids*)globals.region_grids)[region - 1u];
    if (g.decals != 0u)
    {
        r.grid = g.decals;
        r.center = g.center;
    }
    return r;
}

// the ReflProbeData a region's pixels read (0: none)
public uint64_t region_refl_probes(uint region)
{
    if (region == 0u || globals.region_grids == 0u) { return globals.refl_probes; }
    const uint64_t d = ((RegionGrids*)globals.region_grids)[region - 1u].probes;
    return d != 0u ? d : globals.refl_probes;
}

// a region's world (0: the view's own)
public RegionFrame region_world(uint region)
{
    RegionFrame f;
    f.region = region;
    f.to_world = IDENTITY;
    f.to_view = IDENTITY;
    if (region != 0u)
    {
        const ViewRegion v = view_region(region);
        f.to_world = v.to_world;
        f.to_view = v.to_view;
    }
    return f;
}

public RegionChain region_chain(uint region)
{
    RegionChain c;
    c.count = region != 0u ? min(view_region(region).level, TAU_REGION_DEPTH_MAX) : 0u;
    uint r = region;
    for (uint k = c.count; k > 0u; --k)
    {
        const ViewRegion v = view_region(r);
        c.ids[k - 1u] = r;
        c.planes[k - 1u] = v.plane;
        r = v.parent;
    }
    return c;
}

// the world of level k of a chain (0: the view's own): its frame
public RegionFrame chain_frame(RegionChain c, uint k) { return region_world(k != 0u ? c.ids[k - 1u] : 0u); }

// last frame's clip position of p (the view's camera space) in the world of chain c it lies in, through that world's
// camera then
public float4 chain_prev_clip(RegionChain c, float3 p)
{
    const RegionFrame w = chain_frame(c, c.level_at(p));
    return w.region != 0u ? mul(view_region(w.region).prev_view_proj, float4(w.point(p), 1.0f))
                          : mul(globals.prev_view_proj, float4(p, 1.0f));
}

public RegionFrame region_frame(uint2 px) { return region_world(pixel_region(px)); }
