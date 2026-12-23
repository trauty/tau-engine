// air in motion: the world's force fields (force_field_t, systems/force_field.h; air_velocity there is the same)
module tau_force_field;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// how much of a field there is at a world point: 1 inside, 0 from its edge on
float field_share(ForceField* f, float3 at)
{
    if (f.shape == TAU_FORCE_SHAPE_EVERYWHERE) { return 1.0f; }
    const float4 p = float4(at, 1.0f);
    const float3 q = abs(float3(dot(f.world_to_local[0], p), dot(f.world_to_local[1], p), dot(f.world_to_local[2], p)));
    const float d = f.shape == TAU_FORCE_SHAPE_ELLIPSOID ? length(q) : max(q.x, max(q.y, q.z));
    const float s = saturate((1.0f - d) * f.inv_edge);
    return s * s * (3.0f - 2.0f * s);
}

float3 field_velocity(ForceField* f, float3 at)
{
    const float3 r = at - f.center;
    const float4 p = float4(r, 1.0f);
    const float3 around = cross(f.up, r);
    return float3(dot(f.velocity[0], p), dot(f.velocity[1], p), dot(f.velocity[2], p)) +
           around * (f.whirl / max(length(around), f.core)) - r * (f.pull / max(length(r), f.core));
}

// metres per second at a world point, the fields there added up; share: how much air there is in motion or held still
// by one, 0 outside of all
public float3 air_velocity(ForceField* fields, uint count, float3 at, out float share)
{
    float3 sum = 0.0f;
    share = 0.0f;
    for (uint i = 0; i < count; ++i)
    {
        const float s = field_share(fields + i, at);
        if (s <= 0.0f) { continue; }
        sum += s * field_velocity(fields + i, at);
        share += s * (1.0f - share);
    }
    return share > 0.0f ? sum / share : float3(0.0f, 0.0f, 0.0f);
}
