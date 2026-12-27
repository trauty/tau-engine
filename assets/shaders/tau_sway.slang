// plants in the wind (sway_t): sway.slang keeps how each leans, every raster fetch of a vertex bends it with these
module tau_sway;

import tau_globals;

#include "tau/rhi/shader_shared.h"

// waves of the trembling, radians per metre
static const float3 WAVE_A = { 9.1f, 3.7f, 11.3f };
static const float3 WAVE_B = { -7.9f, 5.3f, 8.7f };
// sway_sheared: of its turn
static const float RAYS_TURN = 0.5f;

public SwayPose sway_now(uint deform) { return ((Sway*)globals.sways)[deform].now; }
public SwayPose sway_last(uint deform) { return ((Sway*)globals.sways)[deform].last; }

// r: from the root, at rest
float3 trembling(SwayPose s, float3 r)
{
    const float2 wave = sin(s.phase + float2(dot(r, WAVE_A), dot(r, WAVE_B)));
    return (s.flutter * saturate(dot(r, r) * s.inv_reach_sq)) * float3(0.6f * wave.x, wave.y, -0.6f * wave.x);
}

// the stem as an arc of even curvature, its length kept: w (rest, world) turned along with the stem beside it, then
// the trembling. turn: how what is there turned (quaternion, for sway_turned)
public float3 swayed(SwayPose s, float3 w, out float4 turn)
{
    const float3 r = w - s.root;
    float sn, cs;
    const float h = max(dot(r, s.up), 0.0f);
    sincos(s.curve * h, sn, cs);
    const float half_cos = sqrt(0.5f + 0.5f * cs);
    turn = float4(cross(s.up, s.dir) * (0.5f * sn / half_cos), half_cos);
    float3 offset = 0.0f;
    if (s.curve > 0.0f)
    {
        const float across = dot(r, s.dir);
        offset = s.up * (sn / s.curve - h - across * sn) + s.dir * ((1.0f - cs) * (1.0f / s.curve - across));
    }
    if (s.flutter > 0.0f) { offset += trembling(s, r); }
    return w + offset;
}

public float3 swayed(SwayPose pose, float3 w)
{
    float4 turn;
    return swayed(pose, w, turn);
}

// swayed undone: where w was at rest
public float3 unswayed(SwayPose s, float3 w, out float4 turn)
{
    const float3 r = w - s.root;
    float3 rest = r;
    float angle = 0.0f;
    float3 trembles = 0.0f;
    // the trembling goes by the point at rest: closer each time, under 1 mm at the third
    for (uint i = 0; i < 3; ++i)
    {
        rest = r - trembles;
        angle = 0.0f;
        const float up = dot(rest, s.up);
        if (s.curve > 1e-3f && up > 0.0f)
        {
            // the point's circle around the middle of the stem's arc
            const float radius = 1.0f / s.curve;
            const float inward = radius - dot(rest, s.dir);
            angle = atan2(up, inward);
            rest += s.up * (angle * radius - up) + s.dir * (inward - sqrt(up * up + inward * inward));
        }
        if (s.flutter <= 0.0f) { break; }
        trembles = trembling(s, rest);
    }
    float sn, cs;
    sincos(0.5f * angle, sn, cs);
    turn = float4(cross(s.up, s.dir) * sn, cs);
    return s.root + rest;
}

// the plant's rows for rays, one affine map for all of it: v (from its root, at rest) goes along with the stem and
// turns by RAYS_TURN of what the stem does: all of it would put what hangs beside it into the floor
public float3 sway_sheared(SwayPose s, float3 v)
{
    const float high = dot(v, s.up);
    return v + s.dir * (s.shear.x * high) + s.up * (s.shear.y * high - RAYS_TURN * s.shear.x * dot(v, s.dir));
}

// a normal there, not unit
public float3 sway_sheared_normal(SwayPose s, float3 n)
{
    const float turn = RAYS_TURN * s.shear.x;
    const float high = dot(n, s.up);
    const float side = dot(n, s.dir);
    const float inv = 1.0f / (1.0f + s.shear.y + turn * s.shear.x);
    return n + s.dir * (((1.0f + s.shear.y) * side + turn * high) * inv - side) +
           s.up * ((high - s.shear.x * side) * inv - high);
}

public float3 sway_turned(float4 turn, float3 v)
{ return v + 2.0f * cross(turn.xyz, cross(turn.xyz, v) + turn.w * v); }

// a bounding sphere at rest holds what it held, bent: its middle bent, its radius by the most the bend stretches
public float3 swayed_sphere(SwayPose s, float3 c, inout float radius)
{
    const float across = abs(dot(c - s.root, s.dir)) + radius;
    radius = radius * (1.0f + s.curve * across) + 2.0f * s.flutter;
    return swayed(s, c);
}

// a vertex (object space) as the raster draws it
public float3 instance_vertex(Instance* inst, float3 position)
{
    const float3 w = mul(inst.world, float4(position, 1.0f));
    if ((inst.flags & TAU_INSTANCE_SWAYS) == 0u) { return w; }
    return swayed(sway_now(inst.deform), w);
}

// a triangle's normal, not unit, from its edges as drawn: the side its instance's normals are on
public float3 swayed_normal(float3x4 world, float3 w1, float3 w2)
{ return cross(w1, w2) * (dot(world[0].xyz, cross(world[1].xyz, world[2].xyz)) < 0.0f ? -1.0f : 1.0f); }
