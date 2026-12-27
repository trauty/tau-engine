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

uint gust_hash(int3 cell)
{
    // the pattern repeats every 256 cells (force_field_system::update wraps how far it went)
    const uint3 c = uint3(cell & 255);
    uint n = (c.x * 73856093u) ^ (c.y * 19349663u) ^ (c.z * 83492791u);
    n = (n ^ (n >> 13u)) * 1274126177u;
    return n ^ (n >> 16u);
}

// two smooth noises in [-1, 1]
float2 gust_noise(float3 q)
{
    const float3 base = floor(q);
    const float3 f = q - base;
    const float3 t = f * f * (3.0f - 2.0f * f);
    const int3 cell = int3(base);
    float2 sum = 0.0f;
    for (uint k = 0; k < 8; ++k)
    {
        const int3 corner = int3(k & 1u, (k >> 1u) & 1u, k >> 2u);
        const uint n = gust_hash(cell + corner);
        const float3 w = lerp(1.0f - t, t, float3(corner));
        sum += w.x * w.y * w.z * float2(float(n & 0xFFFFu), float(n >> 16u));
    }
    return sum * (2.0f / 65535.0f) - 1.0f;
}

// the speed comes and goes and the air turns a little to its sides
float3 gusty(ForceField* f, float3 at, float3 v)
{
    if (f.gusts <= 0.0f) { return v; }
    const float2 n = gust_noise((at - f.gust_from) * f.inv_gust_size) * f.gusts;
    return v * (1.0f + n.x) + cross(f.up, v) * (0.5f * n.y);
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
        sum += s * gusty(fields + i, at, field_velocity(fields + i, at));
        share += s * (1.0f - share);
    }
    return share > 0.0f ? sum / share : float3(0.0f, 0.0f, 0.0f);
}
