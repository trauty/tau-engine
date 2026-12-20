// view regions (regions.h): a region pixel's G-buffer holds the far side as the view's camera sees it (depth, normals,
// motion); a pass that reads the world there (lights, shadows, probes, rays, caches) carries the pixel's points and
// directions across its region's links, and a ray's hit back for the screen. The view's own pixels: the identity. A
// screen read landing on another region's pixel is a miss; last frame's region image tells a history tap's region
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

public RegionFrame region_frame(uint2 px)
{
    RegionFrame f;
    f.region = pixel_region(px);
    f.to_world = IDENTITY;
    f.to_view = IDENTITY;
    if (f.region != 0u)
    {
        const ViewRegion v = view_region(f.region);
        f.to_world = v.to_world;
        f.to_view = v.to_view;
    }
    return f;
}
