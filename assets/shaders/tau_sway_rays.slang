// rays from plants (sway_t): the raster bends them, the rays see them sheared as a whole, or at rest (render/sway.h)
module tau_sway_rays;

import tau_globals;
import tau_lighting;
import tau_sway;
import tau_tier;
import tau_trace;

#include "tau/rhi/shader_shared.h"

// offset_ray_origin with its search for level 0, which a plant's rays find through its row for them
float3 plant_ray_origin(float3 p, float3 ng, DrawnLod d, uint instance)
{
    const float3 o = p + ng * drawn_lod_error(d);
    const float3 near = offset_ray_origin(p, ng);
    TraceHit hit;
    if (dot(o - near, ng) > 0.0f && trace_closest(o, -ng, 2.0f * length(o - p), 0xFFu, hit) && hit_from_outside(hit))
    {
        Instance* inst = (Instance*)globals.instances + hit.instance;
        const uint is = (inst.flags & TAU_INSTANCE_RAYS_ONLY) != 0u ? inst.deform : hit.instance;
        if (is == instance) { return o - ng * (hit.t - length(near - p)); }
    }
    return near;
}

// offset_ray_origin of a pixel's surface; SWAYS: the world has plants. One that bends: from where rays have the point,
// else its own leaf lies before the pixel
public float3 drawn_ray_origin<let SWAYS : bool>(float3 p, float3 ng, DrawnLod d)
{
    if (SWAYS && d.id != TAU_VIS_NONE)
    {
        const uint instance = ((uint2*)d.clusters)[d.id >> TAU_MESHLET_TRIANGLE_BITS].x;
        Instance* inst = (Instance*)globals.instances + instance;
        if ((inst.flags & TAU_INSTANCE_SWAYS) != 0u)
        {
            const SwayPose s = sway_now(inst.deform);
            float4 turn;
            float3 at = unswayed(s, p, turn);
            float3 n = sway_turned(float4(-turn.xyz, turn.w), ng);
            if (!TAU_SOFTWARE_RAYS)
            {
                at = s.root + sway_sheared(s, at - s.root);
                n = normalize(sway_sheared_normal(s, n));
            }
            return plant_ray_origin(at, n, d, instance);
        }
    }
    return offset_ray_origin(p, ng, d);
}
