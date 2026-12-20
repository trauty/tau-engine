// the view's maths: device depth to positions and view depth, last frame's exposure, the full-screen triangle
module tau_view;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// the view depth (metres along the view axis) at reverse depth d > 0: the projection is infinite, d = near / depth
public float view_depth(float d) { return globals.projection[2][3] / d; }

// screen uv and device depth d, camera-relative and homogeneous (d = 0: a direction at infinity)
public float4 unproject_rel(float2 uv, float d)
{ return mul(globals.inv_view_proj_rel, float4(uv * 2.0f - 1.0f, d, 1.0f)); }

// the camera-relative position at screen uv and device depth d
public float3 world_rel(float2 uv, float d)
{
    const float4 w = unproject_rel(uv, d);
    return w.xyz / w.w;
}

// a region pixel's (regions.h): the far side placed behind its surface as the view sees it; a pass reading the world
// there carries it across through tau_regions' region_frame
public float3 world_pos(float2 uv, float d)
{
    const float4 w = unproject_rel(uv, d);
    return globals.camera_pos.xyz + w.xyz / w.w;
}

// last frame's pre-exposed values at this frame's exposure
public float history_scale() { return globals.exposure / max(globals.prev_exposure, 1e-30f); }

// the full-screen triangle's vertices 0..2: uv (0..2, y down) and clip position
public float2 fullscreen_uv(uint vertex_id) { return float2((vertex_id << 1) & 2, vertex_id & 2); }

public float4 fullscreen_position(uint vertex_id)
{ return float4(fullscreen_uv(vertex_id) * 2.0f - 1.0f, 0.0f, 1.0f); }
