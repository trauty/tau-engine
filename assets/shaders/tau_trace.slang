module tau_trace;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// the closest hit along a ray through the world's scene; instance is the instance slot, prim the triangle in its part
public struct TraceHit
{
    public float t;
    public uint instance;
    public uint prim;
    public float2 bary;
    public bool front_face;
}

public bool trace_closest(float3 origin, float3 dir, float tmax, uint mask, out TraceHit hit)
{
    hit = { tmax, 0xFFFFFFFFu, 0u, float2(0.0f), true };
    if (globals.tlas == 0) { return false; }

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0f;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(RaytracingAccelerationStructure(globals.tlas), RAY_FLAG_NONE, mask, ray);
    while (q.Proceed()) {}
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) { return false; }

    hit.t = q.CommittedRayT();
    hit.instance = q.CommittedInstanceID();
    hit.prim = q.CommittedPrimitiveIndex();
    hit.bary = q.CommittedTriangleBarycentrics();
    hit.front_face = q.CommittedTriangleFrontFace();
    return true;
}
