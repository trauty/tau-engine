// a step of every plant in the wind (render/sway.cpp): a damped spring towards how far the air around it leans it, then
// its pose of this and of last frame for tau_sway
import tau_globals;
import tau_force_field;

#include "tau/rhi/shader_shared.h"

static const float TAU_2PI = 6.28318531f;
// of the critical damping: it swings back over a few times
static const float DAMPING = 0.2f;
// swings a second of a plant 1 m tall, taller ones slower by the root
static const float SWINGS = 1.5f;
// where along its stem it feels the air
static const float FEELS_AT = 0.6f;
// 1 / s: how fast the trembling follows the air
static const float FOLLOW = 6.0f;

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
    now.up = stem / height;
    now.inv_reach_sq = 1.0f / max(height * height * plant.reach * plant.reach, 1e-8f);
    now._pad = 0.0f;
    // its own motion is air against it
    const float3 last_root = mul(inst.prev_world, float4(plant.root, 1.0f));
    float share;
    float3 air = air_velocity((ForceField*)p.fields, p.field_count, now.root + now.up * (FEELS_AT * height), share);
    air *= share;
    if (p.dt > 0.0f) { air -= (now.root - last_root) / p.dt; }

    const float3 across = air - now.up * dot(air, now.up);
    const float wind = length(across);
    const float3 rest =
        across * (TAU_SWAY_MAX_LEAN * (1.0f - exp(-plant.bend * wind / TAU_SWAY_MAX_LEAN)) / max(wind, 1e-6f));

    const float random = share_of(tid.x);
    const float swings = (plant.frequency > 0.0f ? plant.frequency : SWINGS / sqrt(height)) * (0.85f + 0.3f * random);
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
    float lean = length(s.lean);
    // the boxes hold it this far (sway.cpp)
    const float most = min(TAU_SWAY_MAX_LEAN,
                           1.3f * TAU_SWAY_MAX_LEAN * (1.0f - exp(-plant.bend * TAU_SWAY_STORM / TAU_SWAY_MAX_LEAN)));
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
    s.last.up = normalize(mul((float3x3)inst.prev_world, plant.top));
    s.last.inv_reach_sq = now.inv_reach_sq;
    s.now = now;
    ((Sway*)p.sways)[tid.x] = s;
}
