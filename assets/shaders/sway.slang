// a step of every plant in the wind (render/sway.cpp): a damped spring towards how far the air around it leans it, then
// its pose of this and of last frame for tau_sway; and the plants' rows for rays
import tau_globals;
import tau_force_field;
import tau_sway;

#include "tau/rhi/shader_shared.h"

static const float TAU_2PI = 6.28318531f;
static const float DAMPING = TAU_SWAY_DAMPING;
// 1 / s: how fast the trembling follows the air
static const float FOLLOW = 6.0f;
// of a plant's height to each side of its stem: what a body in it presses aside
static const float YIELDS = 0.35f;
// of its height: where the rows for rays are on the bend, the closest for ferns and shrubs over all their points
static const float SHEARED_AT = 0.7f;
// radians a second a body turns it over at most: past the stem it comes up on the other side, not at once
static const float PRESSES = 25.0f;

float share_of(uint n)
{
    n = (n ^ 61u) ^ (n >> 16u);
    n *= 9u;
    n ^= n >> 4u;
    n *= 0x27D4EB2Du;
    n ^= n >> 15u;
    return float(n & 0xFFFFu) / 65535.0f;
}

float3 any_across(float3 up)
{ return normalize(abs(up.x) < 0.7f ? cross(up, float3(1.0f, 0.0f, 0.0f)) : cross(up, float3(0.0f, 0.0f, 1.0f))); }

// a stem's direction, scaled to nothing too
float3 stem_up(float3 stem)
{
    const float len = length(stem);
    return len > 0.0f ? stem / len : float3(0.0f, 1.0f, 0.0f);
}

// how far (radians, along the lean) a solid field presses a plant's stem over: until what gives way of it, YIELDS of
// its height to each side, is out of the shape, and no further than most, less where it touches further down
float3 press(ForceField* f, float3 root, float3 up, float height, float3 leans, float most)
{
    const float4 p = float4(root, 1.0f);
    const float3 q0 = float3(dot(f.world_to_local[0], p), dot(f.world_to_local[1], p), dot(f.world_to_local[2], p));
    const float3 qd = height * float3(dot(f.world_to_local[0].xyz, up), dot(f.world_to_local[1].xyz, up),
                                      dot(f.world_to_local[2].xyz, up));
    // where the upright stem comes closest to its middle, and how far out that is: 1 on its surface
    const float t = saturate(-dot(q0, qd) / max(dot(qd, qd), 1e-12f));
    const float3 q = q0 + qd * t;
    const float3 a = abs(q);
    const float out_there = max(f.shape == TAU_FORCE_SHAPE_ELLIPSOID ? length(q) : max(a.x, max(a.y, a.z)), 1e-4f);
    const float3 to = root + up * (t * height) - f.center;
    const float3 across = to - up * dot(to, up);
    const float side = length(across);
    const float away = max(length(to), 1e-5f);
    const float radius = away / out_there;
    const float depth = radius - away + YIELDS * min(height, 1.0f) * (side / away);
    if (depth <= 0.0f) { return 0.0f; }
    // right over the stem either way is out: the way it leans already
    const float sure = saturate(2.0f * side / radius);
    const float leaning = length(leans);
    const float3 keep = leaning > 0.05f ? leans / leaning : side > 0.0f ? across / side : any_across(up);
    float3 dir = (side > 0.0f ? across * (sure / side) : 0.0f) + keep * (1.0f - sure);
    const float len = length(dir);
    dir = len > 1e-3f ? dir / len : keep;
    // an arc of the angle x over the stem is about x t^2 height / 2 out there
    return dir * min(2.0f * depth / (height * max(t * t, 0.04f)), most * t);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_sway(uint3 tid: SV_DispatchThreadID)
{
    const SwayParams p = getBufferAs<SwayParams>(pc.object_buffer)[0];
    if (tid.x >= p.count) { return; }
    const SwayPlant plant = ((SwayPlant*)p.plants)[tid.x];
    if (plant.instance == TAU_INSTANCE_NONE) { return; }
    const Instance inst = ((Instance*)p.instances)[plant.instance];
    Sway s = {};
    if (tid.x < p.kept) { s = ((Sway*)p.before)[tid.x]; }
    const bool starts = tid.x >= p.kept || s.started != plant.start;

    const float3 stem = mul((float3x3)inst.world, plant.top);
    const float height = max(length(stem), 1e-4f);
    SwayPose now;
    now.root = mul(inst.world, float4(plant.root, 1.0f));
    now.up = stem_up(stem);
    now.inv_reach_sq = 1.0f / max(height * height * plant.reach * plant.reach, 1e-8f);
    // its own motion is air against it
    const float3 last_root = mul(inst.prev_world, float4(plant.root, 1.0f));
    float share;
    float3 air = air_velocity((ForceField*)p.fields, p.field_count, now.root + now.up * (TAU_SWAY_FEELS_AT * height), share);
    air *= share;
    if (p.dt > 0.0f) { air -= (now.root - last_root) / p.dt; }

    const float3 across = air - now.up * dot(air, now.up);
    const float wind = length(across);
    const float3 rest =
        across * (TAU_SWAY_MAX_LEAN * (1.0f - exp(-plant.bend * wind / TAU_SWAY_MAX_LEAN)) / max(wind, 1e-6f));

    const float random = share_of(tid.x);
    const float swings = (plant.frequency > 0.0f ? plant.frequency : TAU_SWAY_SWINGS / sqrt(height)) *
                         (TAU_SWAY_LEAST_SWINGS + 0.3f * random);
    if (starts)
    {
        s.lean = rest;
        s.speed = 0.0f;
        s.air = length(air);
        s.started = plant.start;
        s.now.phase = float2(random, share_of(tid.x + 0x5bd1e995u)) * TAU_2PI;
    }
    else if (p.dt > 0.0f)
    {
        // the exact motion over dt with the air as it is now: the same at any frame rate
        const float w = TAU_2PI * swings;
        const float wd = w * sqrt(1.0f - DAMPING * DAMPING);
        const float decay = exp(-DAMPING * w * p.dt);
        float sn, cs;
        sincos(wd * p.dt, sn, cs);
        const float3 y = s.lean - now.up * dot(s.lean, now.up) - rest;
        const float3 v = s.speed - now.up * dot(s.speed, now.up);
        s.lean = rest + decay * (y * cs + (v + DAMPING * w * y) * (sn / wd));
        s.speed = decay * (v * cs - (DAMPING * w * v + w * w * y) * (sn / wd));
        s.air = lerp(length(air), s.air, exp(-FOLLOW * p.dt));
    }
    // the boxes hold it this far (sway.cpp)
    const float most = min(TAU_SWAY_MAX_LEAN,
                           1.3f * TAU_SWAY_MAX_LEAN * (1.0f - exp(-plant.bend * TAU_SWAY_STORM / TAU_SWAY_MAX_LEAN)));
    if (p.dt > 0.0f)
    {
        const float3 before = s.lean;
        for (uint i = 0; i < p.field_count; ++i)
        {
            ForceField* f = (ForceField*)p.fields + i;
            if (f.solid <= 0.0f) { continue; }
            const float3 need = press(f, now.root, now.up, height, before, most);
            const float amount = length(need);
            if (amount <= 0.0f) { continue; }
            const float3 dir = need / amount;
            const float lacks = amount - dot(s.lean, dir);
            if (lacks <= 0.0f) { continue; }
            s.lean += dir * min(lacks, PRESSES * p.dt);
            // it does not swing back into it
            s.speed -= dir * min(dot(s.speed, dir), 0.0f);
        }
    }
    float lean = length(s.lean);
    if (lean > most)
    {
        const float3 out_dir = s.lean / lean;
        s.lean = out_dir * most;
        s.speed -= out_dir * max(dot(s.speed, out_dir), 0.0f);
        lean = most;
    }
    // still air: straight again, nothing left to bend
    if (wind == 0.0f && lean < 2e-4f && length(s.speed) < 2e-3f)
    {
        s.lean = 0.0f;
        s.speed = 0.0f;
        lean = 0.0f;
    }
    if (s.air < 1e-3f) { s.air = 0.0f; }

    now.curve = lean / height;
    const float x = SHEARED_AT * lean;
    now.shear = x > 1e-4f ? float2((1.0f - cos(x)) / x, sin(x) / x - 1.0f) : 0.0f;
    now.dir = lean > 0.0f ? s.lean / lean : any_across(now.up);
    const float felt = min(s.air, TAU_SWAY_MOST_AIR);
    now.flutter = plant.flutter * felt;
    now.phase = s.now.phase;
    if (!starts) { now.phase += p.dt * TAU_2PI * (1.3f + 0.35f * felt) * float2(1.0f, 1.31f); }
    now.phase -= TAU_2PI * floor(now.phase / TAU_2PI);

    // where the instance was: a teleport and a carry over a link move it there, not from there
    s.last = s.now;
    if (starts) { s.last = now; }
    s.last.root = last_root;
    s.last.up = stem_up(mul((float3x3)inst.prev_world, plant.top));
    s.last.inv_reach_sq = now.inv_reach_sq;
    s.now = now;
    ((Sway*)p.sways)[tid.x] = s;
}

// m as rays see it; NORMAL: Instance.normal
float3x4 sheared_world<let NORMAL : bool>(SwayPose s, float3x4 m)
{
    float3x4 o;
    [unroll]
    for (uint k = 0; k < 4; ++k)
    {
        float3 c = float3(m[0][k], m[1][k], m[2][k]);
        if (NORMAL) { c = sway_sheared_normal(s, c); }
        else { c = k == 3 ? s.root + sway_sheared(s, c - s.root) : sway_sheared(s, c); }
        o[0][k] = c.x;
        o[1][k] = c.y;
        o[2][k] = c.z;
    }
    return o;
}

// the plants' rows for rays: Instance and TLAS row
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_sway_rays(uint3 tid: SV_DispatchThreadID)
{
    const SwayRayParams p = getBufferAs<SwayRayParams>(pc.object_buffer)[0];
    if (tid.x >= p.count) { return; }
    const SwayTwin t = ((SwayTwin*)p.twins)[tid.x];
    const Sway s = ((Sway*)p.sways)[t.sway];
    Instance* from = (Instance*)p.instances + t.instance;
    Instance* to = (Instance*)p.instances + t.twin;
    const float3x4 world = sheared_world<false>(s.now, from.world);
    to.world = world;
    to.prev_world = sheared_world<false>(s.last, from.prev_world);
    to.normal = sheared_world<true>(s.now, from.normal);
    // VkAccelerationStructureInstanceKHR: the transform first
    float4* row = (float4*)(p.tlas_rows + uint64_t(t.twin) * 64);
    row[0] = world[0];
    row[1] = world[1];
    row[2] = world[2];
}
